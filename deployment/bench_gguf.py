"""Paired generation benchmark; CPU by default, optional GPU quality screening."""
import argparse
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import read_rows, write_rows, write_json
from deployment.quantize_dory import runtime, fresh, read_model

NUMBER = re.compile(r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?")


def numbers(text):
    return Counter((Decimal(s.rstrip("%").replace(",", "")), s.endswith("%"))
                   for s in NUMBER.findall(text))


def numeric_counts(prediction, reference):
    pred, ref = numbers(prediction), numbers(reference)
    return sum((pred & ref).values()), sum(pred.values()), sum(ref.values())


def request(url, payload=None, timeout=600):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def rss(pid):
    # Linux VmHWM is a true process high-water mark; macOS reports sampled RSS.
    try:
        s = Path(f"/proc/{pid}/status").read_text()
        return int(re.search(r"^VmHWM:\s+(\d+)", s, re.M).group(1)) * 1024, "VmHWM"
    except (OSError, AttributeError):
        try:
            return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True)) * 1024, "sampled RSS"
        except (OSError, ValueError, subprocess.CalledProcessError):
            return None, None


def generate(url, row, n_predict, seed):
    data = request(url + "/completion", dict(prompt=row["prompt"], temperature=0.0,
                   seed=seed, n_predict=n_predict, stream=False, cache_prompt=False,
                   stop=["<|im_end|>"], return_tokens=True))
    if data.get("truncated") or not isinstance(data.get("content"), str):
        raise RuntimeError(f"Invalid or truncated completion: {row['id']}")
    t = data["timings"]
    if data.get("tokens_evaluated") != len(row["prompt"]):
        raise RuntimeError(f"Prompt token mismatch: {row['id']}")
    return dict(id=row["id"], reference=row["reference"], prediction=data["content"].strip(),
                generated_tokens=t["predicted_n"], prompt_tokens=t["prompt_n"],
                prefill_ms=t["prompt_ms"], decode_ms=t["predicted_ms"],
                stop_type=data.get("stop_type"), tokens_cached=data.get("tokens_cached"))


def benchmark(server, model, rows, args, logfile):
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    command = [server, "-m", model, "--host", "127.0.0.1", "--port", port,
               "-ngl", args.gpu_layers, "-t", args.threads, "-tb", args.threads, "-np", 1,
               "-c", args.ctx, "-b", args.batch, "-ub", args.batch,
               "--no-context-shift", "--override-kv", f"dory2.num_loops=int:{args.loops}"]
    with open(logfile, "w", encoding="utf-8") as log:
        start = time.perf_counter()
        proc = subprocess.Popen(list(map(str, command)), stdout=log, stderr=subprocess.STDOUT)
        try:
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited ({proc.returncode}); see {logfile}")
                if time.perf_counter() - start > args.startup_timeout:
                    raise TimeoutError(f"Server startup timed out: {logfile}")
                try:
                    if request(url + "/health", timeout=2).get("status") == "ok":
                        break
                except (OSError, urllib.error.URLError, TimeoutError):
                    pass
                time.sleep(0.5)
            startup = time.perf_counter() - start
            # Untimed warmup, using the same prompt format and loop count.
            generate(url, rows[0], min(16, args.max_new_tokens), args.seed)
            peak, mem_kind = rss(proc.pid)
            records = []
            start = time.perf_counter()
            for i, row in enumerate(rows):
                before = time.perf_counter()
                rec = generate(url, row, args.max_new_tokens, args.seed)
                rec["latency_seconds"] = time.perf_counter() - before
                records.append(rec)
                mem, kind = rss(proc.pid)
                if mem is not None:
                    peak, mem_kind = max(peak or 0, mem), kind
                print(f"{model.name}: {i+1}/{len(rows)}", flush=True)
            elapsed = time.perf_counter() - start
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    count = len(records)
    matched, pred, ref = map(sum, zip(*(numeric_counts(r["prediction"], r["reference"]) for r in records)))
    toks = sum(r["generated_tokens"] for r in records)
    decode = sum(r["decode_ms"] for r in records) / 1000
    nt = sum(r["prompt_tokens"] for r in records)
    prefill = sum(r["prefill_ms"] for r in records) / 1000
    metrics = dict(model_bytes=model.stat().st_size, n=count, gpu_layers_requested=args.gpu_layers, startup_seconds=startup,
        eval_seconds=elapsed, mean_latency_seconds=elapsed/count,
        decode_tokens_per_second=toks/decode if decode else None,
        prefill_tokens_per_second=nt/prefill if prefill else None,
        peak_rss_bytes=peak, memory_measurement=mem_kind,
        generated_tokens=toks, reached_limit=sum(r["stop_type"]=="limit" for r in records),
        empty_predictions=sum(not r["prediction"] for r in records),
        numeric_precision=matched/pred if pred else None, numeric_recall=matched/ref if ref else None)
    return records, metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--llama", required=True)
    p.add_argument("--models", nargs="+", required=True, help="label=/path/to/model.gguf")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=32, help="0 = all prepared evaluation rows")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--gpu-layers", type=int, default=0, help="0 for CPU deployment benchmark; 999 for GPU quality screening")
    p.add_argument("--loops", type=int, choices=range(1, 5), default=2)
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--max-new-tokens", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--startup-timeout", type=int, default=300)
    p.add_argument("--bertscore", action="store_true", help="Requires bert-score and roberta-large")
    p.add_argument("--score-device", default="cpu")
    a = p.parse_args()
    if a.limit < 0 or a.gpu_layers < 0 or min(a.threads, a.ctx, a.batch, a.max_new_tokens) < 1 or a.batch > a.ctx:
        p.error("Invalid benchmark parameters")
    llama = runtime(a.llama)
    rows = read_rows(a.data)
    if a.limit:
        rows = rows[:a.limit]
    if not rows or any(len(r["prompt"])+a.max_new_tokens >= a.ctx for r in rows):
        raise ValueError("Empty evaluation or insufficient context")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Repeated evaluation IDs")
    models = {}
    for spec in a.models:
        label, file = spec.split("=", 1)
        if not re.fullmatch(r"[A-Za-z0-9_-]+", label) or label in models:
            raise ValueError(f"Invalid/duplicate model label {label}")
        models[label] = Path(file).resolve()
        read_model(models[label])
    out = fresh(a.out)
    records, metrics = {}, {}
    for label, model in models.items():
        records[label], metrics[label] = benchmark(llama/"build/bin/llama-server",
                                                   model, rows, a, out/f"{label}.log")
        write_rows(out/f"{label}.jsonl", records[label])
    paired = {}
    if a.bertscore:
        from bert_score import BERTScorer
        from evaluate import bootstrap
        scorer = BERTScorer(lang="en", model_type="roberta-large",
                            rescale_with_baseline=False, device=a.score_device)
        for label, rr in records.items():
            _, _, f = scorer.score([r["prediction"] for r in rr],
                                   [r["reference"] for r in rr], batch_size=16)
            for r, score in zip(rr, f.tolist()):
                r["bertscore_f1"] = score
            metrics[label]["bertscore_f1"] = float(f.mean())
            write_rows(out/f"{label}.jsonl", rr)
        if "bf16" in records:
            base = [r["bertscore_f1"] for r in records["bf16"]]
            for label, rr in records.items():
                if label != "bf16":
                    paired[label] = bootstrap([r["bertscore_f1"] for r in rr], base, a.seed)
    write_json(out/"results.json", dict(args=vars(a), metrics=metrics, paired_bertscore_vs_bf16=paired,
        note="BERTScore and numeric token overlap are proxies, not financial factual accuracy. Host RSS includes runtime state but excludes GPU memory; only --gpu-layers 0 measures CPU-only inference. File size is weights on disk."))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
