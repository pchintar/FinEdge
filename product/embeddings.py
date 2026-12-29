import os
from pathlib import Path


class LocalEmbeddings:
    def __init__(self, path):
        from sentence_transformers import SentenceTransformer
        self.model=SentenceTransformer(str(path),device="cpu",local_files_only=True)

    def __call__(self,texts):
        vectors=self.model.encode(texts,batch_size=16,normalize_embeddings=True,show_progress_bar=False)
        return [v.astype("<f4").tobytes() for v in vectors]


def load(path):
    if not Path(path).is_dir():
        return None
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"
    return LocalEmbeddings(path)
