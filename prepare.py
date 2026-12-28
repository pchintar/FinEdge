import argparse
import random
from collections import Counter
from pathlib import Path
from common import DATASET, digest, norm, write_rows, write_json

def clean(split, name):
    seen = set()
    out = []
    for i, r in enumerate(split):
        q = str(r.get("Question") or "").strip()
        a = str(r.get("Answer") or "").strip()
        if not q or not a:
            continue
        key = digest(norm(q) + "\0" + norm(a))
        if key in seen and name != "test":
            continue
        seen.add(key)
        title = norm(r.get("Title") or "") or norm(q)
        out.append(dict(id=f"{name}:{i}", question=q, answer=a,
                        group=digest(title), topic=str(r.get("Topic") or "unknown")))
    return out

def split_train(rows, validation_size, seed, test):
    test_questions = {norm(r["question"]) for r in test}
    groups = {}
    for r in rows:
        if norm(r["question"]) in test_questions:
            continue
        groups.setdefault(r["group"], []).append(r)
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    val, train = [], []
    for g in order:
        (val if len(val) < validation_size else train).extend(groups[g])
    val_questions = {norm(r["question"]) for r in val}
    train = [r for r in train if norm(r["question"]) not in val_questions]
    assert not ({r["group"] for r in train} & {r["group"] for r in val})
    return train, val

def main():
    from datasets import load_dataset
    from huggingface_hub import HfApi
    p=argparse.ArgumentParser()
    p.add_argument("--out",default="data")
    p.add_argument("--revision",default=None)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--validation-size",type=int,default=1000)
    a=p.parse_args()
    rev=a.revision or HfApi().dataset_info(DATASET).sha
    ds=load_dataset(DATASET,revision=rev)
    test=clean(ds["test"],"test")
    rows=clean(ds["train"],"train")
    train,val=split_train(rows,a.validation_size,a.seed,test)
    overlap=len({r["group"] for r in train} & {r["group"] for r in test})
    for name, split in (("train",train),("validation",val),("test",test)):
        write_rows(Path(a.out)/f"{name}.jsonl",split)
    manifest=dict(dataset=DATASET, revision=rev, seed=a.seed, raw_train=len(ds["train"]),
                  raw_test=len(ds["test"]), train=len(train), validation=len(val), test=len(test),
                  removed_train=len(ds["train"])-len(train)-len(val),
                  train_test_shared_article_groups=overlap,
                  topics=dict(Counter(r["topic"] for r in train)))
    write_json(Path(a.out)/"manifest.json",manifest)
    print(manifest)
if __name__=="__main__":
    main()
