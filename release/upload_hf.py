"""Consolidate the two evaluated GGUF files and a single card into one private HF repo."""
import argparse
from getpass import getpass
from inspect import signature
from pathlib import Path
from huggingface_hub import HfApi, CommitOperationAdd, CommitOperationCopy, hf_hub_download

ROOT = Path(__file__).resolve().parent
OWNER = "pchintar0512"
REPO = "Dory2.0-4B-Financial-GGUF"
BASE = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
REV = "d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be"
SPECS = (
    ("Dory2.0-4B-Financial-BF16-GGUF", "FinEdge-BF16.gguf", 8243634720),
    ("Dory2.0-4B-Financial-Q4-Mixed-GGUF", "quants/q4-protected.gguf", 2930746080),
)

def sibling(info, filename):
    return next((f for f in info.siblings if f.rfilename == filename), None)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, help="Use local GGUF files instead of server-side copy")
    p.add_argument("--cards-only", action="store_true", help="Update an existing combined repo without changing weights")
    a = p.parse_args()
    token = getpass("Hugging Face write token (hidden, not stored): ").strip()
    api = HfApi(token=token)
    if api.whoami()["name"] != OWNER:
        raise RuntimeError("Authenticated account does not match expected owner")
    dest = f"{OWNER}/{REPO}"
    if not a.cards_only:
        api.create_repo(dest, repo_type="model", private=True, exist_ok=True)
    info = api.model_info(dest, files_metadata=True)
    if not info.private and not a.cards_only:
        raise RuntimeError(f"Refusing to change weights of an existing public repo: {dest}")
    ops = [CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(ROOT / "README.md"))]
    if not a.cards_only:
        upstream = hf_hub_download(BASE, "README.md", revision=REV, token=token)
        for name, path in (("LICENSE.md", ROOT/"LICENSE.md"),
                           ("LICENSE.OpenMDW-1.1", ROOT/"LICENSE.OpenMDW-1.1"),
                           ("UPSTREAM_MODEL_CARD.md", Path(upstream))):
            ops.append(CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path)))
    for old, relative, size in SPECS:
        filename = old + ".gguf"
        existing = sibling(info, filename)
        if existing is not None:
            if existing.size != size:
                raise RuntimeError(f"Unexpected size in destination: {filename}")
            continue
        if a.cards_only:
            raise RuntimeError(f"Expected checkpoint missing: {filename}")
        if a.model_dir is not None:
            path = a.model_dir / relative
            if path.stat().st_size != size:
                raise ValueError(f"Unexpected file size: {path}")
            ops.append(CommitOperationAdd(path_in_repo=filename, path_or_fileobj=str(path)))
        else:
            src = f"{OWNER}/{old}"
            source_info = api.model_info(src, files_metadata=True)
            source_file = sibling(source_info, filename)
            if source_file is None or source_file.size != size:
                raise RuntimeError(f"Source checkpoint missing or wrong size: {src}")
            if "src_repo_id" not in signature(CommitOperationCopy).parameters:
                raise RuntimeError("This huggingface_hub version lacks server-side cross-repo copy. Rerun with --model-dir pointing to the original GGUF directory.")
            ops.append(CommitOperationCopy(src_path_in_repo=filename,
                        path_in_repo=filename, src_repo_id=src, src_repo_type="model",
                        src_revision=source_info.sha))
    api.create_commit(repo_id=dest, repo_type="model", operations=ops,
                      commit_message="Update model card" if a.cards_only else "Consolidate BF16 and Q4-Mixed checkpoints")
    verified = api.model_info(dest, files_metadata=True)
    for old, _, size in SPECS:
        f = sibling(verified, old+".gguf")
        if f is None or f.size != size:
            raise RuntimeError(f"Remote size verification failed: {old}")
    print(f"Both files verified: https://huggingface.co/{dest}")
    print("Existing separate repositories were left unchanged.")

if __name__ == "__main__":
    main()
