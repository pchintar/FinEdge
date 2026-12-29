# FinEdge Local

A local financial workspace using the existing two-loop Q4-Protected Dory2-4B GGUF. No model files, document uploads, or conversations are committed.

## Quick start (Intel Mac)

Prerequisites: Python 3.11 recommended, Node.js 20+, CMake and Xcode command line tools. The selected GGUF should be at `~/Downloads/FinEdge/q4-protected.gguf`.

From the repository root:

```bash
# Build once if the pinned CPU runtime is not already built.
BUILD_JOBS=4 bash deployment/build_llama.sh "$HOME/llama-dory2" cpu

# Install once; downloads the local MiniLM retrieval model.
PYTHON=python3.11 bash product/setup.sh --hybrid

# Terminal 1: launch the selected model, two loops, CPU only.
bash product/run_model.sh

# Terminal 2: verify real inference and start the app.
.venv/finedge-product/bin/python -m product.smoke
bash product/run.sh
```

Open http://127.0.0.1:8000. Use `bash product/setup.sh` without `--hybrid` for a smaller keyword-only installation. For offline use, install dependencies and embedding weights first. Existing documents uploaded before enabling embeddings should be removed and re-uploaded to index vectors. Use `FINEDGE_GGUF`, `FINEDGE_SERVER`, `FINEDGE_THREADS`, `FINEDGE_CONTEXT`, and `FINEDGE_DATA_DIR` to change local paths/settings; match the context setting in both terminals. The 4096-token default is the verified SCC runtime configuration, not a claim about the model's architectural maximum context.

## Features and behavior

- Upload text PDFs, CSV and XLSX. Index source page or spreadsheet row, retaining column labels in excerpts. Scanned PDF OCR and uncached Excel formula recalculation are not included. CSV must be UTF-8; first row must contain headers. Limits: 25 MiB/file, 500 PDF pages, 100 columns, 25,000 rows/table, 10,000 indexed excerpts/document.
- Explicit document selection switches chat into grounded mode; keyword FTS5 plus local normalized MiniLM vectors are fused with reciprocal-rank scoring if embeddings are installed. The model sees only selected excerpts fitting the token budget; its cited IDs must match the provided IDs. Valid IDs alone do not establish factual entailment. Grounded chat currently does not carry earlier turns into the model prompt. General chat retains up to six recent turns.
- Calculate common financial ratios and growth with Decimal. Input amounts must share units/currency. Table analytics uses fixed, parameterized DuckDB aggregation, not model-generated SQL. Numeric values beyond supported precision or nonnumeric cells are explicitly excluded; count counts nonempty cells. The user chooses a table, aggregation and optional grouping. Row provenance is returned. These tools are separate dashboard modes, not automatic LLM function calling.
- SQLite persists extracted content, tables and chat history under `~/.finedge/`. Removing a document deletes its index and stored tabular data; previous chat citations remain until the conversation is cleared. This is local persistence, not encrypted storage or secure erasure. Keep the service bound to loopback.
- The model adapter and runtime are unchanged. No external APIs are used after setup. The product uses the pinned llama-server's `/apply-template`, `/tokenize` and `/completion` routes, and checks the exact rendered token count against the configured budget. The actual model must be smoke-tested on target hardware before any inference or RAM claims.

## Verification

```bash
.venv/finedge-product/bin/python -m pip install -r product/requirements-test.txt
.venv/finedge-product/bin/python -m unittest discover -s product/tests -v
(cd product/frontend && npm run build)
.venv/finedge-product/bin/python -m product.smoke
```

Unit/integration tests use a simulated llama-server for API and citation behavior. The separate smoke command runs real inference. Application-level financial accuracy, retrieval recall, citation entailment, latency/RAM and Intel Mac compatibility still require evaluation. The product is a research prototype; review the training data's noncommercial terms before distributing derived model weights or commercial deployment.
