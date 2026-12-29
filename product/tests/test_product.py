import io
import tempfile
import unittest
from pathlib import Path
from fastapi.testclient import TestClient
from product.storage import Store
from product.analytics import calculate,aggregate
from product.model import LocalModel,NO_SOURCES
from product.api import create_app

HEADERS={"X-FinEdge-Local":"1"}
CSV=b"Period,Revenue,COGS,Region\n2024,100,60,East\n2025,150,80,East\n2025,50,25,West\n2026,missing,20,West\n"
class FakeModel(LocalModel):
    def healthy(self):return True
    def request(self,path,data=None,timeout=180):
        if path=="/apply-template":
            return {"prompt":str(data["messages"])}
        if path=="/tokenize":
            return {"tokens":list(range(len(data["content"])//4+1))}
        if path=="/completion":
            return {"content":"The revenue was 150. [S1]","stop_type":"eos"}
        raise AssertionError(path)

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.store=Store(Path(self.tmp.name)/"test.sqlite")
    def tearDown(self):self.tmp.cleanup()
    def test_calculations(self):
        self.assertEqual(calculate("gross_margin",{"revenue":"100","cost_of_goods_sold":"60"})["value"],"40")
        self.assertEqual(calculate("growth",{"prior":"100","current":"125"})["value"],"25")
        with self.assertRaises(ValueError):calculate("current_ratio",{"current_assets":"100","current_liabilities":"0"})
        with self.assertRaises(ValueError):calculate("growth",{"prior":"NaN","current":"1"})
    def test_csv_retrieval_and_delete(self):
        doc=self.store.ingest("financials.csv",CSV)
        self.assertEqual(doc["chunks"],4)
        self.assertTrue(self.store.ingest("copy.csv",CSV)["duplicate"])
        found=self.store.retrieve("2025 revenue East",[doc["id"]])
        self.assertTrue(found)
        self.assertIn("row",found[0]["location"])
        self.assertEqual(self.store.retrieve("Revenue",[]),[])
        self.store.remove(doc["id"])
        self.assertEqual(self.store.retrieve("Revenue",[doc["id"]]),[])
        self.assertEqual(self.store.tables(),[])
    def test_excel(self):
        from openpyxl import Workbook
        w=Workbook();s=w.active;s.title="Balance";s.append(["Assets","Liabilities"]);s.append([100,70])
        b=io.BytesIO();w.save(b)
        doc=self.store.ingest("report.xlsx",b.getvalue())
        self.assertEqual(doc["tables"],1)
        self.assertEqual(self.store.retrieve("Assets",[doc["id"]])[0]["location"],"Balance, row 2")
    def test_pdf(self):
        from reportlab.pdfgen import canvas
        b=io.BytesIO()
        pdf=canvas.Canvas(b);pdf.drawString(50,700,"Total revenue: 1234");pdf.showPage();pdf.save()
        doc=self.store.ingest("report.pdf",b.getvalue())
        result=self.store.retrieve("revenue",[doc["id"]])
        self.assertEqual(result[0]["location"],"Page 1")
        self.assertIn("1234",result[0]["text"])
    def test_analytics(self):
        self.store.ingest("financials.csv",CSV)
        tid=self.store.tables()[0]["id"]
        r=aggregate(self.store,tid,"Revenue","sum","Region")
        self.assertEqual(r["excluded_count"],1)
        self.assertEqual(r["results"][0]["value"],"250")
        self.assertEqual(r["results"][0]["rows"],[2,3])
        self.assertEqual(aggregate(self.store,tid,"Revenue","mean")["results"][0]["value"],"100")
        with self.assertRaises(ValueError):aggregate(self.store,tid,"Revenue","DROP TABLE")
    def test_model_context_and_citations(self):
        m=FakeModel(context=750,max_new=100)
        src={"document":"a.csv","location":"row 2","text":"Revenue: 150"}
        answer,sources=m.answer("What is revenue?",[],[src],True)
        self.assertEqual(sources[0]["label"],"S1")
        self.assertEqual(m.answer("What is revenue?",[],[],True),(NO_SOURCES,[]))
        self.assertEqual(m.answer("What is revenue?",[],[dict(src,text="x"*5000)],True),(NO_SOURCES,[]))
        with self.assertRaises(ValueError):m.answer("x"*5000,[],[],False)
        with self.assertRaises(ValueError):LocalModel("https://example.com")
    def test_api_end_to_end(self):
        with TestClient(create_app(store=self.store,model=FakeModel())) as c:
            self.assertEqual(c.get("/api/status").json()["model_ready"],True)
            self.assertEqual(c.post("/api/documents",files={"file":("a.csv",CSV)}).status_code,403)
            self.assertEqual(c.post("/api/documents",headers={**HEADERS,"Origin":"https://other.example"},files={"file":("a.csv",CSV)}).status_code,403)
            r=c.post("/api/documents",headers=HEADERS,files={"file":("a.csv",CSV)})
            self.assertEqual(r.status_code,200,r.text)
            r=c.post("/api/chat",headers=HEADERS,json={"session":"test","question":"Revenue 2025","documents":[r.json()["id"]]})
            self.assertEqual(r.status_code,200,r.text)
            self.assertEqual(len(r.json()["sources"]),1)
            self.assertEqual(len(c.get("/api/history/test").json()),2)
            self.assertEqual(c.delete("/api/history/test",headers=HEADERS).status_code,200)
            self.assertEqual(c.get("/api/history/test").json(),[])
            r=c.post("/api/calculate",headers=HEADERS,json={"kind":"growth","values":{"prior":"100","current":"120"}})
            self.assertEqual(r.status_code,200,r.text)
    def test_invalid_citation_rejected(self):
        class Bad(FakeModel):
            def request(self,path,data=None,timeout=180):
                if path=="/completion":return {"content":"Invented. [S99]"}
                return super().request(path,data,timeout)
        self.assertEqual(Bad().answer("Revenue?",[],[{"document":"a","location":"row 1","text":"Revenue: 10"}],True),(NO_SOURCES,[]))

if __name__=="__main__":unittest.main()
