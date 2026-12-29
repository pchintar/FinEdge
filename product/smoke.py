"""Use the actual local llama-server; no network services, training or GPU."""
import json
from product.model import LocalModel
import os
import time

model=LocalModel(os.environ.get("FINEDGE_MODEL_URL","http://127.0.0.1:8080"),
    int(os.environ.get("FINEDGE_CONTEXT","4096")))
if not model.healthy():
    raise SystemExit("Start bash product/run_model.sh first")
start=time.perf_counter()
answer,_=model.answer("What is working capital? Answer in one sentence.",[],[],False)
print(json.dumps({"answer":answer,"elapsed_seconds":round(time.perf_counter()-start,3)},indent=2))
source={"document":"Example.csv","location":"CSV, row 2","text":"Company: Example | Current assets: 120 | Current liabilities: 80"}
start=time.perf_counter()
answer,citations=model.answer("What are Example's current assets? Cite your source.",[],[source],True)
print(json.dumps({"answer":answer,"cited_sources":citations,"elapsed_seconds":round(time.perf_counter()-start,3)},indent=2))
if not citations:
    raise SystemExit("Grounded smoke test did not return a valid source citation")
