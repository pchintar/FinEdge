import os
import threading
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Literal
from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware
from product.storage import Store
from product.embeddings import load
from product.model import LocalModel, ModelError
from product.analytics import FORMULAS, calculate, aggregate

MAX_UPLOAD=25*1024*1024


class Chat(BaseModel):
    session: str=Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    question: str=Field(min_length=1,max_length=10000)
    documents: list[int]=Field(default_factory=list,max_length=50)


class Calculation(BaseModel):
    kind: str
    values: dict[str,str]


class Analytics(BaseModel):
    table_id: int
    column: str
    operation: Literal["sum","mean","min","max","count"]
    group_by: str|None=None


def create_app(store=None,model=None,embed=None):
    supplied_store=store is not None
    @asynccontextmanager
    async def lifespan(app):
        root=Path(os.environ.get("FINEDGE_DATA_DIR",Path.home()/".finedge"))
        app.state.store=store if supplied_store else Store(root/"workspace.sqlite3")
        app.state.model=model if model is not None else LocalModel(os.environ.get("FINEDGE_MODEL_URL","http://127.0.0.1:8080"),
            int(os.environ.get("FINEDGE_CONTEXT","4096")))
        app.state.embed=embed if supplied_store else load(root/"embeddings")
        app.state.lock=threading.Lock()
        yield

    app=FastAPI(title="FinEdge Local",lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware,allowed_hosts=["127.0.0.1","localhost","[::1]","testserver"])

    @app.middleware("http")
    async def local_only(request: Request,call_next):
        # Browser cross-origin requests must never mutate local financial data.
        if request.method not in ("GET","HEAD","OPTIONS"):
            origin=request.headers.get("origin")
            if origin and origin not in (f"http://{request.headers.get('host')}",f"https://{request.headers.get('host')}"):
                return JSONResponse({"detail":"Cross-origin request denied"},403)
            if request.headers.get("x-finedge-local")!="1":
                return JSONResponse({"detail":"Missing local request header"},403)
        length=request.headers.get("content-length")
        if length and length.isdigit() and int(length)>MAX_UPLOAD+65536:
            return JSONResponse({"detail":"Request too large"},413)
        response=await call_next(request)
        response.headers["Cache-Control"]="no-store"
        response.headers["X-Content-Type-Options"]="nosniff"
        return response

    @app.exception_handler(ValueError)
    async def value_error(request,exc):
        return JSONResponse({"detail":str(exc)},400)

    @app.exception_handler(ModelError)
    async def model_error(request,exc):
        return JSONResponse({"detail":str(exc)},503)

    @app.get("/api/status")
    def status():
        return {"model_ready":app.state.model.healthy(),"retrieval":"hybrid" if app.state.embed else "keyword",
                "context":app.state.model.context}

    @app.get("/api/documents")
    def documents():
        return app.state.store.documents()

    @app.post("/api/documents")
    def upload(file: UploadFile=File(...)):
        raw=file.file.read(MAX_UPLOAD+1)
        if len(raw)>MAX_UPLOAD:
            raise HTTPException(413,"File exceeds 25 MiB")
        try:
            return app.state.store.ingest(file.filename or "document",raw,app.state.embed)
        except ValueError:
            raise
        except Exception as e:
            raise HTTPException(400,"Could not parse document. Verify that it is a valid, unencrypted PDF/CSV/XLSX.") from e
        finally:
            file.file.close()

    @app.delete("/api/documents/{doc}")
    def delete(doc: int):
        if not app.state.store.remove(doc):
            raise HTTPException(404,"Document not found")
        return {"deleted":True}

    @app.get("/api/history/{session}")
    def history(session: str):
        return app.state.store.history(session)

    @app.delete("/api/history/{session}")
    def clear(session: str):
        app.state.store.clear(session)
        return {"cleared":True}

    @app.post("/api/chat")
    def chat(data: Chat):
        question=data.question.strip()
        if not question:
            raise ValueError("Question cannot be empty")
        if not app.state.lock.acquire(blocking=False):
            raise HTTPException(409,"Another model request is running")
        try:
            store=app.state.store
            if not set(data.documents)<={d["id"] for d in store.documents()}:
                raise ValueError("Selected document no longer exists")
            sources=store.retrieve(question,data.documents,app.state.embed)
            answer,citations=app.state.model.answer(question,store.history(data.session,6),sources,bool(data.documents))
            store.save_turn(data.session,question,answer,citations)
            return {"role":"assistant","content":answer,"sources":citations}
        finally:
            app.state.lock.release()

    @app.get("/api/calculations")
    def calculations():
        return {k:{"inputs":v[0],"formula":v[1],"unit":v[2]} for k,v in FORMULAS.items()}

    @app.post("/api/calculate")
    def calc(data: Calculation):
        return calculate(data.kind,data.values)

    @app.get("/api/tables")
    def tables():
        return app.state.store.tables()

    @app.post("/api/analytics")
    def analytics(data: Analytics):
        return aggregate(app.state.store,data.table_id,data.column,data.operation,data.group_by)

    dist=Path(__file__).parent/"frontend"/"dist"
    if dist.is_dir():
        app.mount("/",StaticFiles(directory=dist,html=True),name="dashboard")
    else:
        @app.get("/")
        def root():
            return {"detail":"Dashboard not built. Run product/setup.sh, or open /docs for the API."}
    return app


app=create_app()
