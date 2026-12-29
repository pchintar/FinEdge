"""Upload verified GGUF checkpoints and model cards to private HF repositories."""
import argparse
from getpass import getpass
from pathlib import Path
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download

ROOT = Path(__file__).resolve().parent
BASE = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
REV = "d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be"
SPECS = (
    ("Dory2.0-4B-Financial-BF16-GGUF", "FinEdge-BF16.gguf", 8243634720, "bf16"),
    ("Dory2.0-4B-Financial-Q4-Mixed-GGUF", "quants/q4-protected.gguf", 2930746080, "q4"),
)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--cards-only", action="store_true", help="Update existing model cards without uploading weights")
    p.add_argument("--owner", default="pchintar0512")
    a = p.parse_args()
    if not a.cards_only:
        if a.model_dir is None:
            p.error("--model-dir is required unless --cards-only is set")
        for name, relative, size, card in SPECS:
            path = a.model_dir / relative
            if path.stat().st_size != size:
                raise ValueError(f"Unexpected model file size: {path}")
    token = getpass("Hugging Face write token (hidden, not stored): ").strip()
    api = HfApi(token=token)
    if api.whoami()["name"] != a.owner:
        raise RuntimeError("Authenticated account does not match --owner")
    upstream = None if a.cards_only else hf_hub_download(BASE, "README.md", revision=REV, token=token)
    for name, relative, size, card in SPECS:
        repo = f"{a.owner}/{name}"
        if not a.cards_only:
            api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
        info = api.model_info(repo, files_metadata=True)
        if not info.private and not a.cards_only:
            raise RuntimeError(f"Refusing to upload weights to existing public repo: {repo}")
        pairs = [(ROOT / card / "README.md", "README.md")]
        if a.cards_only:
            uploaded = next((f for f in info.siblings if f.rfilename == name + ".gguf"), None)
            if uploaded is None or uploaded.size != size:
                raise RuntimeError(f"Expected checkpoint missing: {repo}")
        else:
            pairs.extend([
                (a.model_dir / relative, name + ".gguf"),
                (ROOT / "LICENSE.md", "LICENSE.md"),
                (ROOT / "LICENSE.OpenMDW-1.1", "LICENSE.OpenMDW-1.1"),
                (Path(upstream), "UPSTREAM_MODEL_CARD.md"),
            ])
        api.create_commit(
            repo_id=repo, repo_type="model",
            operations=[CommitOperationAdd(path_in_repo=dest, path_or_fileobj=str(src))
                        for src, dest in pairs],
            commit_message="Revise model card" if a.cards_only else "Upload evaluated financial GGUF checkpoint and model card",
        )
        info = api.model_info(repo, files_metadata=True)
        uploaded = next((f for f in info.siblings if f.rfilename == name + ".gguf"), None)
        if uploaded is None or uploaded.size != size:
            raise RuntimeError(f"Remote size verification failed: {repo}")
        print(f"{'Model card updated' if a.cards_only else 'Private upload verified'}: https://huggingface.co/{repo}", flush=True)

if __name__ == "__main__":
    main()
