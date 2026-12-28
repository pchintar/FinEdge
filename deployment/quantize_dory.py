"""CPU-native, recurrence-aware Dory2 GGUF export and quantization."""
import argparse
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import DORY_MODEL, encode, norm, read_rows, write_json, write_rows

LLAMA_REV = "c7a2009584dce855eb7dece379010e89f1ceb521"
LOOPS = (1, 2, 3, 4)
CONTROL = re.compile(r"^(?:loop_.*|state_update|blk\.\d+\.(?:loop_.*|ssm_alpha|ssm_beta))\.weight$")
CORE = re.compile(r"^blk\.(\d+)\.(?:ffn_up|ffn_down|attn_[qkv]|attn_output|attn_gate|ssm_out)\.weight$")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fresh(path):
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path


def adapter_pairs(keys):
    pairs = {}
    for name in keys:
        match = re.fullmatch(r"base_model\.model\.(.+)\.lora_([AB])\.weight", name)
        if not match:
            raise ValueError(f"Unsupported adapter tensor: {name}")
        target, side = match.groups()
        pairs.setdefault(target + ".weight", {})[side] = name
    if not pairs or any(set(pair) != {"A", "B"} for pair in pairs.values()):
        raise ValueError("Incomplete LoRA A/B pairs")
    return pairs


def merge(args):
    """Merge into the exact HF tensor layout without loading native GDP kernels."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    from huggingface_hub import snapshot_download

    adapter = Path(args.adapter).resolve()
    config = json.loads((adapter / "adapter_config.json").read_text())
    if config.get("peft_type") != "LORA" or config.get("bias", "none") != "none":
        raise ValueError("Only the project's bias-free vanilla LoRA is supported")
    for setting in ("use_dora", "use_rslora", "fan_in_fan_out", "modules_to_save", "rank_pattern",
                    "alpha_pattern", "lora_bias", "target_parameters", "alora_invocation_tokens"):
        if config.get(setting):
            raise ValueError(f"Unsupported LoRA setting: {setting}")
    if config.get("base_model_name_or_path") != DORY_MODEL:
        raise ValueError("Adapter was not trained on the expected Dory2 checkpoint")
    rank = int(config["r"])
    if rank < 1:
        raise ValueError("Invalid LoRA rank")
    scale = float(config["lora_alpha"]) / rank
    base = Path(args.base)
    if not base.is_dir():
        if args.base != DORY_MODEL:
            raise ValueError("Use the original Dory2 HF repo or its local snapshot")
        base = Path(snapshot_download(args.base, revision=args.revision,
                    local_files_only=args.local_files_only, allow_patterns=[
                        "*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "LICENSE*"]))
    base = base.resolve()
    model_cfg = json.loads((base / "config.json").read_text())
    if model_cfg.get("model_type") != "dory2":
        raise ValueError("Not a Dory2 HF checkpoint")
    lora_path = adapter / "adapter_model.safetensors"
    weights = load_file(str(lora_path), device="cpu")
    pairs = adapter_pairs(weights)
    shards = sorted(base.glob("*.safetensors"))
    if not shards:
        raise ValueError("No base safetensors found")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    seen = set()
    out = fresh(args.out)
    for f in base.iterdir():
        if f.is_file() and f.suffix in (".json", ".txt", ".model", ".jinja", ".tiktoken"):
            shutil.copyfile(f, out / f.name)
    # Preserve the tokenizer used during training, if it was exported.
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                 "added_tokens.json", "chat_template.jinja", "vocab.json", "merges.txt"):
        if (adapter / name).is_file():
            shutil.copyfile(adapter / name, out / name)
    for shard in shards:
        tensors = load_file(str(shard), device="cpu")
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {"format": "pt"}
        for name, w in tensors.items():
            if name not in pairs:
                continue
            if name in seen:
                raise ValueError(f"Duplicate base weight {name}")
            pair = pairs[name]
            A, B = (weights[pair[k]] for k in ("A", "B"))
            if w.ndim != 2 or A.shape != (rank, w.shape[1]) or B.shape != (w.shape[0], rank):
                raise ValueError(f"LoRA shape mismatch for {name}: {w.shape}, {A.shape}, {B.shape}")
            if not w.is_floating_point():
                raise ValueError(f"Base tensor is not floating-point: {name}")
            w = w.clone()
            tensors[name] = w
            A = A.to(args.device, dtype=torch.float32)
            for start in range(0, w.shape[0], 1024):
                end = min(start + 1024, w.shape[0])
                block = w[start:end].to(args.device, dtype=torch.float32)
                block.addmm_(B[start:end].to(args.device, dtype=torch.float32), A, alpha=scale)
                if not torch.isfinite(block).all().item():
                    raise ValueError(f"Nonfinite merge: {name}")
                w[start:end].copy_(block.to(device="cpu", dtype=w.dtype))
            seen.add(name)
        save_file(tensors, str(out / shard.name), metadata=metadata)
        print(f"Merged {shard.name}: {len(seen)}/{len(pairs)} projections", flush=True)
        del tensors
    if seen != set(pairs):
        raise ValueError(f"Unmatched adapter tensors: {sorted(set(pairs)-seen)}")
    model_cfg["n_recurrent_loops"] = 2
    write_json(out / "config.json", model_cfg)
    write_json(out / "finedge_merge.json", dict(base=str(base), adapter=str(adapter),
                adapter_sha256=sha(lora_path), rank=rank, scale=scale, merged=len(seen),
                base_shards=[dict(name=f.name, sha256=sha(f)) for f in shards]))
    print(f"Merged checkpoint: {out}", flush=True)


def eval_rows(tok, rows, limit, max_length):
    if limit and limit > len(rows):
        raise ValueError("Evaluation limit exceeds split")
    selected = rows[:limit] if limit else rows
    if not selected:
        raise ValueError("Empty evaluation split")
    result = []
    for r in selected:
        e = encode(tok, r, max_length, False)
        if e is None:
            raise ValueError(f"Evaluation row too long: {r['id']}")
        result.append(dict(id=r["id"], prompt=e["prompt_ids"], reference=r["answer"]))
    return result


def heldout(args):
    from dory_backend import load_dory_tokenizer
    tok = load_dory_tokenizer(args.tokenizer)
    rows = read_rows(args.data)
    if any(not r["id"].startswith("test:") for r in rows):
        raise ValueError("Expected the prepared held-out test split")
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    write_rows(out, eval_rows(tok, rows, args.limit, args.max_length))


def prepare(args):
    from dory_backend import load_dory_tokenizer
    tok = load_dory_tokenizer(args.tokenizer)
    train = read_rows(args.train)
    val = read_rows(args.validation)
    excluded = {norm(r["question"]) for r in val}
    for test in args.exclude:
        excluded.update(norm(r["question"]) for r in read_rows(test))
    if {r["id"] for r in train} & {r["id"] for r in val}:
        raise ValueError("Training/validation IDs overlap")
    if any(not r["id"].startswith("train:") for r in train):
        raise ValueError("Calibration must use the prepared training split")
    eligible = [r for r in train if norm(r["question"]) not in excluded]
    random.Random(args.seed).shuffle(eligible)
    selected, text = [], []
    for r in eligible:
        encoded = encode(tok, r, args.max_length)
        if encoded is None:
            continue
        # Do not let the tokenizer strip chat-turn control tokens.
        text.append(tok.decode(encoded["input_ids"], skip_special_tokens=False,
                               clean_up_tokenization_spaces=False))
        selected.append(r["id"])
        if len(selected) == args.samples:
            break
    if len(selected) != args.samples:
        raise ValueError("Not enough eligible calibration rows")
    validation = eval_rows(tok, val, args.eval_limit, args.max_length)
    out = fresh(args.out)
    (out / "calibration.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    write_rows(out / "validation.jsonl", validation)
    write_json(out / "manifest.json", dict(seed=args.seed, train_sha256=sha(args.train),
        validation_sha256=sha(args.validation), excluded=[dict(path=x, sha256=sha(x)) for x in args.exclude],
        calibration_ids=selected, validation_ids=[x["id"] for x in validation],
        calibration_sha256=sha(out / "calibration.txt"), eval_sha256=sha(out / "validation.jsonl")))


def run(cmd, log):
    print("+", " ".join(map(str, cmd)), flush=True)
    with open(log, "w", encoding="utf-8") as f:
        result = subprocess.run(list(map(str, cmd)), stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        tail = Path(log).read_text(errors="replace")[-5000:]
        raise RuntimeError(f"Exit {result.returncode}; {log}\n{tail}")


def runtime(path):
    path = Path(path).resolve()
    rev = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if rev != LLAMA_REV:
        raise ValueError(f"Expected llama.cpp {LLAMA_REV}, got {rev}")
    sys.path.insert(0, str(path / "gguf-py"))
    return path


def read_model(path):
    from gguf import GGUFReader
    reader = GGUFReader(path)
    def field(k):
        return reader.fields[k].contents()
    if field("general.architecture") != "dory2":
        raise ValueError("Expected Dory2 GGUF")
    # The physical count is read from the metadata, not the virtual loop depth.
    ni = int(field("dory2.input_layer_count"))
    nr = int(field("dory2.recurrent_layer_count"))
    names = {t.name: (t.tensor_type.name, int(t.n_elements), tuple(map(int, t.shape)))
             for t in reader.tensors}
    return ni, nr, names


def imatrix_data(path):
    import numpy as np
    from gguf import GGUFReader
    r = GGUFReader(path)
    counts, sums = {}, {}
    for t in r.tensors:
        if t.name.endswith(".counts"):
            counts[t.name[:-7]] = np.asarray(t.data, dtype=np.float64).flatten().copy()
        elif t.name.endswith(".in_sum2"):
            sums[t.name[:-8]] = np.asarray(t.data, dtype=np.float64).flatten().copy()
    if not counts or set(counts) != set(sums):
        raise ValueError(f"Missing calibration counts or sums: {path}")
    for n in counts:
        if (not np.isfinite(counts[n]).all() or not np.isfinite(sums[n]).all()
                or (counts[n] <= 0).any() or (sums[n] < 0).any()):
            raise ValueError(f"Invalid calibration statistics: {path}: {n}")
    return counts, sums


def audit_counts(matrices, ni, nr, names):
    """Verify physical shared tensors were observed once per loop, not only step 0."""
    core = {name: int(CORE.fullmatch(name).group(1)) for name in names if CORE.fullmatch(name)}
    if not any(i < ni for i in core.values()) or not any(ni <= i < ni+nr for i in core.values()):
        raise ValueError("No recognizable input/recurrent projections")
    # Every normal dense projection should have the same token rows per invocation.
    rows = None
    for k, (counts, _) in matrices.items():
        sample = [counts[n].item() for n, i in core.items() if i < ni and n in counts]
        if not sample:
            raise ValueError("No input-layer observations")
        base = sample[0]
        if rows is None:
            rows = base
        if base != rows:
            raise ValueError("Different calibration token budget across loop settings")
        for n, i in core.items():
            expected = base * (k if ni <= i < ni+nr else 1)
            if n not in counts or counts[n].size != 1 or counts[n].item() != expected:
                raise ValueError(f"Loop coverage failure at K={k}, {n}: expected {expected}, got {counts.get(n)}")
    return dict(tokens_per_budget=int(rows), audited_projections=len(core),
                shared_projections=sum(ni <= i < ni+nr for i in core.values()))


def audit_sum(matrices, merged):
    import numpy as np
    for index in (0, 1):
        expected = {}
        for data in matrices.values():
            for name, v in data[index].items():
                expected[name] = expected.get(name, 0) + v
        if set(merged[index]) != set(expected):
            raise ValueError("Merged matrix tensor names differ")
        for name, v in expected.items():
            if not np.allclose(merged[index][name], v, rtol=2e-6, atol=1e-7):
                raise ValueError(f"Matrix accumulation mismatch for {name}")


def protected_types(names):
    # Low-rank loop controls and GDP transition gates. Keep high precision
    # rather than trusting an imatrix that ignores single-vector condition inputs.
    return {name: "f16" for name, (_, _, shape) in names.items()
            if len(shape) == 2 and CONTROL.fullmatch(name)}


def quantize(args):
    llama = runtime(args.llama)
    bins = llama / "build/bin"
    bf16 = Path(args.model).resolve()
    calib = Path(args.calibration).resolve()
    ni, nr, names = read_model(bf16)
    if any(t not in {"F32", "F16", "BF16"} for t, _, _ in names.values()):
        raise ValueError("Source must be original unquantized merged GGUF, not a requantized model")
    if sha(calib) != json.loads((calib.parent / "manifest.json").read_text())["calibration_sha256"]:
        raise ValueError("Calibration corpus differs from preparation manifest")
    out = fresh(args.out)
    matrices = {}
    reuse = Path(args.reuse_calibration).resolve() if args.reuse_calibration else None
    if reuse:
        report = reuse / "quantization.json"
        if report.is_file():
            prior = json.loads(report.read_text())
            if (prior["source_sha256"] != sha(bf16) or prior["calibration_sha256"] != sha(calib)
                    or prior["ctx"] != args.ctx or prior["chunks"] != args.chunks
                    or prior["loops"] != args.loops):
                raise ValueError("Prior calibration does not match requested configuration")
        else:
            print("Reusing explicitly selected interrupted-run calibration; verify source model and corpus match.", flush=True)
    for k in args.loops:
        target = out / f"imatrix-k{k}.gguf"
        if reuse:
            shutil.copyfile(reuse / target.name, target)
            log = reuse / f"calibration-k{k}.log"
            if log.is_file():
                shutil.copyfile(log, out / log.name)
        else:
            run([bins/"llama-imatrix", "-m", bf16, "-f", calib, "-o", target,
                 "--override-kv", f"dory2.num_loops=int:{k}", "-ngl", args.gpu_layers,
                 "-c", args.ctx, "-b", args.ctx, "-ub", args.ctx, "-t", args.threads,
                 "--chunks", args.chunks, "--parse-special", "--process-output"],
                out / f"calibration-k{k}.log")
        matrices[k] = imatrix_data(target)
    audit = audit_counts(matrices, ni, nr, names)
    if audit["tokens_per_budget"] < args.chunks * (args.ctx - 1):
        raise ValueError(f"Too few calibration tokens: {audit}")
    combined = out / "imatrix-trajectory.gguf"
    command = [bins/"llama-imatrix", "-m", bf16, "-c", args.ctx, "-b", args.ctx,
               "--in-file", ",".join(str(out/f"imatrix-k{k}.gguf") for k in args.loops),
               "-o", combined]
    run(command, out/"combine.log")
    audit_sum(matrices, imatrix_data(combined))
    protected = protected_types(names)
    if not protected or "state_update.weight" not in protected:
        raise ValueError("Missing Dory2 recurrence-control tensors")
    overrides = out / "protected-tensors.txt"
    overrides.write_text("".join(f"^{re.escape(name)}$={kind}\n"
                                  for name, kind in sorted(protected.items())))
    candidates = {
        "q4-plain": [],
        "q4-single": ["--imatrix", out / "imatrix-k1.gguf"],
        "q4-trajectory": ["--imatrix", combined],
        "q4-protected": ["--imatrix", combined, "--tensor-type-file", overrides],
    }
    if 1 not in args.loops:
        del candidates["q4-single"]
    if args.q5:
        candidates["q5-protected"] = candidates["q4-protected"]
    sizes = {}
    for label, options in candidates.items():
        path = out/f"{label}.gguf"
        run([bins/"llama-quantize", *options, bf16, path,
             "Q5_K_M" if label.startswith("q5") else "Q4_K_M", args.threads],
            out/f"{label}.log")
        _, _, quant_names = read_model(path)
        if set(quant_names) != set(names):
            raise ValueError(f"Tensor name mismatch in {label}")
        if label.endswith("protected"):
            for n in protected:
                if quant_names[n][0] not in {"F16", "F32", "BF16"}:
                    raise ValueError(f"Protection ignored for {n}: {quant_names[n][0]}")
        sizes[label] = path.stat().st_size
    write_json(out / "quantization.json", dict(runtime=LLAMA_REV, source=str(bf16),
        source_sha256=sha(bf16), calibration_sha256=sha(calib), loops=args.loops,
        ctx=args.ctx, chunks=args.chunks, coverage=audit, protected=protected,
        reused_calibration=str(reuse) if reuse else None,
        protected_parameters=sum(names[n][1] for n in protected), bytes=sizes,
        method="Diagonal trajectory calibration using native GGUF imatrix, not full GPTQ"))
    print("Quantization and coverage audit PASS:", sizes, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--adapter", required=True)
    m.add_argument("--base", default=DORY_MODEL)
    m.add_argument("--revision")
    m.add_argument("--local-files-only", action="store_true")
    m.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    m.add_argument("--threads", type=int, default=8)
    m.add_argument("--out", required=True)
    m.set_defaults(func=merge)
    prep = sub.add_parser("prepare")
    prep.add_argument("--tokenizer", default=DORY_MODEL)
    prep.add_argument("--train", required=True)
    prep.add_argument("--validation", required=True)
    prep.add_argument("--exclude", nargs="*", default=[])
    prep.add_argument("--out", required=True)
    prep.add_argument("--samples", type=int, default=256)
    prep.add_argument("--eval-limit", type=int, default=128)
    prep.add_argument("--max-length", type=int, default=2048)
    prep.add_argument("--seed", type=int, default=42)
    prep.set_defaults(func=prepare)
    h = sub.add_parser("heldout", help="Prepare test inputs only after candidate selection")
    h.add_argument("--tokenizer", default=DORY_MODEL)
    h.add_argument("--data", required=True)
    h.add_argument("--out", required=True)
    h.add_argument("--limit", type=int, default=0)
    h.add_argument("--max-length", type=int, default=2048)
    h.set_defaults(func=heldout)
    q = sub.add_parser("quantize")
    q.add_argument("--llama", required=True)
    q.add_argument("--model", required=True)
    q.add_argument("--calibration", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--loops", nargs="+", type=int, choices=LOOPS, default=list(LOOPS))
    q.add_argument("--ctx", type=int, default=512)
    q.add_argument("--chunks", type=int, default=16)
    q.add_argument("--threads", type=int, default=8)
    q.add_argument("--gpu-layers", type=int, default=0)
    q.add_argument("--reuse-calibration", help="Directory of existing matrices from the same model, corpus and token budget; re-audited before quantization")
    q.add_argument("--q5", action="store_true")
    q.set_defaults(func=quantize)
    a = p.parse_args()
    for key in ("threads", "samples", "eval_limit", "ctx", "chunks"):
        if hasattr(a, key) and getattr(a, key) < 1:
            p.error(f"{key} must be positive")
    if a.command == "heldout" and a.limit < 0:
        p.error("Limit must be nonnegative")
    if a.command == "quantize" and (len(set(a.loops)) != len(a.loops) or a.ctx < 32):
        p.error("Use distinct loop budgets and context >=32")
    a.func(a)


if __name__ == "__main__":
    main()
