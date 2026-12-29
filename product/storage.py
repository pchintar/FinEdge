import csv
import hashlib
import io
import json
import re
import sqlite3
from pathlib import Path
from contextlib import contextmanager

MAX_ROWS = 25000
MAX_COLUMNS = 100
MAX_CHUNKS = 10000
MAX_TEXT = 6000000


class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.db() as c:
            c.executescript("""
                CREATE TABLE IF NOT EXISTS documents(id INTEGER PRIMARY KEY, name TEXT NOT NULL,
                    sha TEXT UNIQUE NOT NULL, kind TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, doc INTEGER NOT NULL
                    REFERENCES documents(id) ON DELETE CASCADE, location TEXT NOT NULL, text TEXT NOT NULL,
                    embedding BLOB);
                CREATE VIRTUAL TABLE IF NOT EXISTS search USING fts5(text, content='chunks', content_rowid='id');
                CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
                    INSERT INTO search(rowid,text) VALUES(new.id,new.text); END;
                CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
                    INSERT INTO search(search,rowid,text) VALUES('delete',old.id,old.text); END;
                CREATE TABLE IF NOT EXISTS tables(id INTEGER PRIMARY KEY, doc INTEGER NOT NULL
                    REFERENCES documents(id) ON DELETE CASCADE, name TEXT NOT NULL, headers TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS rows(table_id INTEGER NOT NULL REFERENCES tables(id) ON DELETE CASCADE,
                    row_number INTEGER NOT NULL, values_json TEXT NOT NULL, PRIMARY KEY(table_id,row_number));
                CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY, session TEXT NOT NULL,
                    role TEXT NOT NULL, content TEXT NOT NULL, sources TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS message_session ON messages(session,id);
            """)

    @contextmanager
    def db(self):
        c = sqlite3.connect(self.path, timeout=30)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys=ON")
        try:
            with c:
                yield c
        finally:
            c.close()

    def documents(self):
        with self.db() as c:
            return [dict(r) for r in c.execute("""SELECT d.id,d.name,d.kind,
                (SELECT count(*) FROM chunks WHERE doc=d.id) AS chunks
                FROM documents d ORDER BY d.id DESC""")]

    def remove(self, doc):
        with self.db() as c:
            return c.execute("DELETE FROM documents WHERE id=?", (doc,)).rowcount

    def ingest(self, name, raw, embed=None):
        name = Path(name).name[:250]
        kind = Path(name).suffix.lower()
        digest = hashlib.sha256(raw).hexdigest()
        chunks, tables = extract(kind, raw)
        if not chunks:
            raise ValueError("No readable text or table rows found. Scanned PDFs require OCR first.")
        if len(chunks) > MAX_CHUNKS or sum(len(t) for _,t in chunks) > MAX_TEXT:
            raise ValueError("Document exceeds indexing limits; split into smaller files.")
        with self.db() as c:
            existing = c.execute("SELECT id FROM documents WHERE sha=?", (digest,)).fetchone()
            if existing:
                return {"id": existing["id"], "duplicate": True}
        vectors = embed([t for _,t in chunks]) if embed else [None]*len(chunks)
        with self.db() as c:
            existing = c.execute("SELECT id FROM documents WHERE sha=?", (digest,)).fetchone()
            if existing:
                return {"id": existing["id"], "duplicate": True}
            doc = c.execute("INSERT INTO documents(name,sha,kind) VALUES(?,?,?)", (name,digest,kind)).lastrowid
            c.executemany("INSERT INTO chunks(doc,location,text,embedding) VALUES(?,?,?,?)",
                [(doc,loc,t,v) for (loc,t),v in zip(chunks,vectors,strict=True)])
            for sheet,headers,rows in tables:
                tid = c.execute("INSERT INTO tables(doc,name,headers) VALUES(?,?,?)",
                    (doc,sheet,json.dumps(headers))).lastrowid
                c.executemany("INSERT INTO rows VALUES(?,?,?)",
                    [(tid,n,json.dumps(v,ensure_ascii=False)) for n,v in rows])
        return {"id":doc,"duplicate":False,"chunks":len(chunks),"tables":len(tables)}

    def tables(self):
        with self.db() as c:
            return [{**dict(r),"headers":json.loads(r["headers"])} for r in c.execute("""
                SELECT t.id,t.name,t.headers,d.name AS document,
                (SELECT count(*) FROM rows WHERE table_id=t.id) AS row_count
                FROM tables t JOIN documents d ON d.id=t.doc ORDER BY t.id""")]

    def table(self, table_id):
        with self.db() as c:
            t = c.execute("""SELECT t.*,d.name AS document FROM tables t JOIN documents d ON d.id=t.doc
                WHERE t.id=?""",(table_id,)).fetchone()
            if not t:
                raise ValueError("Unknown table")
            rows = [(r["row_number"],json.loads(r["values_json"])) for r in
                c.execute("SELECT * FROM rows WHERE table_id=? ORDER BY row_number",(table_id,))]
        return dict(t),json.loads(t["headers"]),rows

    def history(self, session, limit=50):
        with self.db() as c:
            rows = c.execute("""SELECT role,content,sources FROM messages WHERE session=?
                ORDER BY id DESC LIMIT ?""",(session,limit)).fetchall()
        return [{**dict(r),"sources":json.loads(r["sources"])} for r in reversed(rows)]

    def save_turn(self, session, question, answer, sources):
        with self.db() as c:
            c.executemany("INSERT INTO messages(session,role,content,sources) VALUES(?,?,?,?)",
                [(session,"user",question,"[]"),(session,"assistant",answer,json.dumps(sources,ensure_ascii=False))])

    def clear(self, session):
        with self.db() as c:
            c.execute("DELETE FROM messages WHERE session=?",(session,))

    def retrieve(self, question, docs, embed=None, limit=5):
        if not docs:
            return []
        docs = list(dict.fromkeys(docs))
        marks = ",".join("?" for _ in docs)
        words = list(dict.fromkeys(re.findall(r"\b[^\W_]+\b",question.casefold())))[:30]
        query = " OR ".join('"'+w+'"' for w in words)
        with self.db() as c:
            keyword = c.execute(f"""SELECT ch.id FROM search JOIN chunks ch ON ch.id=search.rowid
                WHERE search MATCH ? AND ch.doc IN ({marks}) ORDER BY bm25(search) LIMIT 30""",
                (query,*docs)).fetchall() if words else []
            scores = {r["id"]:1/(60+i) for i,r in enumerate(keyword)}
            if embed:
                import numpy as np
                q = np.frombuffer(embed([question])[0],dtype="<f4")
                sims = []
                for r in c.execute(f"SELECT id,embedding FROM chunks WHERE doc IN ({marks}) AND embedding IS NOT NULL",docs):
                    v = np.frombuffer(r["embedding"],dtype="<f4")
                    if v.shape==q.shape:
                        sims.append((float(q@v),r["id"]))
                for i,(sim,cid) in enumerate(sorted(sims,reverse=True)[:30]):
                    if sim >= .25:
                        scores[cid] = scores.get(cid,0)+1/(60+i)
            ids = sorted(scores,key=lambda k:(-scores[k],k))[:limit]
            result=[]
            for cid in ids:
                r=c.execute("""SELECT ch.id,ch.location,ch.text,d.name AS document
                    FROM chunks ch JOIN documents d ON ch.doc=d.id WHERE ch.id=?""",(cid,)).fetchone()
                result.append(dict(r))
            return result


def headers_for(row):
    if len(row)>MAX_COLUMNS:
        raise ValueError("Too many columns")
    seen=set(); result=[]
    for i,v in enumerate(row):
        base=str(v).strip() if v is not None else ""
        base=base or f"Column {i+1}"
        name=base; n=2
        while name in seen:
            name=f"{base} ({n})"; n+=1
        seen.add(name); result.append(name)
    return result


def sheet_rows(name, iterator, prefix):
    first=next(iterator,None)
    if not first or not any(v is not None and str(v).strip() for v in first):
        return [],None
    headers=headers_for(first)
    rows=[]; chunks=[]
    for n,row in enumerate(iterator,2):
        if n>MAX_ROWS+1:
            raise ValueError("Table too large; split it into smaller files")
        if len(row)>len(headers) and any(v is not None and str(v).strip() for v in row[len(headers):]):
            raise ValueError("Row has values outside header columns")
        values=[str(v) if v is not None else "" for v in row[:len(headers)]]
        values+=[""]*(len(headers)-len(values))
        if not any(v.strip() for v in values):
            continue
        rows.append((n,values))
        line=" | ".join(f"{h}: {v}" for h,v in zip(headers,values) if v.strip())
        if len(line)>12000:
            raise ValueError("Table row is too long to index; shorten cells")
        for j in range(0,len(line),1000):
            chunks.append((f"{prefix}, row {n}",line[j:j+1000]))
    return chunks,(name,headers,rows)


def extract(kind,raw):
    chunks=[]; tables=[]
    if kind==".pdf":
        import pdfplumber
        with pdfplumber.open(io.BytesIO(raw)) as pdf:
            if len(pdf.pages)>500:
                raise ValueError("PDF exceeds 500 pages")
            for i,page in enumerate(pdf.pages,1):
                text=page.extract_text() or ""
                for start in range(0,len(text),850):
                    t=text[start:start+1050].strip()
                    if t:
                        chunks.append((f"Page {i}",t))
                page.close()
    elif kind==".csv":
        reader=csv.reader(io.StringIO(raw.decode("utf-8-sig"),newline=""))
        c,t=sheet_rows("CSV",iter(reader),"CSV")
        chunks.extend(c)
        if t: tables.append(t)
    elif kind==".xlsx":
        import zipfile
        from openpyxl import load_workbook
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            if sum(x.file_size for x in z.infolist())>100_000_000:
                raise ValueError("Expanded workbook is too large")
        book=load_workbook(io.BytesIO(raw),read_only=True,data_only=True,keep_links=False)
        try:
            for sheet in book:
                if (sheet.max_column or 0)>MAX_COLUMNS or (sheet.max_row or 0)>MAX_ROWS+1:
                    raise ValueError("Worksheet exceeds limits")
                c,t=sheet_rows(sheet.title,iter(sheet.values),sheet.title)
                chunks.extend(c)
                if t: tables.append(t)
        finally:
            book.close()
    else:
        raise ValueError("Supported formats: PDF, CSV, XLSX")
    return chunks,tables
