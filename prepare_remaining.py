"""Create the exact complement of the two completed training subsets."""
import argparse
from common import read_rows, write_rows, write_json
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",default="data/remaining.jsonl")
    a=p.parse_args()
    all_rows=read_rows("data/train.jsonl")
    selected=read_rows("data/selected/tshirt.jsonl")
    extension=read_rows("data/extension.jsonl")
    ids=lambda rows:{r["id"] for r in rows}
    all_ids,first,second=map(ids,(all_rows,selected,extension))
    if len(all_ids)!=len(all_rows) or len(first)!=len(selected) or len(second)!=len(extension):
        raise RuntimeError("Duplicate row IDs")
    if len(all_rows)!=169959 or len(first)!=50000 or len(second)!=25000:
        raise RuntimeError("Unexpected prepared dataset/subset sizes; recover original files.")
    if first & second or not (first|second)<=all_ids:
        raise RuntimeError("Prior training sets are inconsistent with the prepared train split")
    rows=[r for r in all_rows if r["id"] not in first|second]
    if len(rows)!=94959: raise RuntimeError("Unexpected complement size")
    write_rows(a.out,rows)
    write_json(Path(a.out).with_suffix(".manifest.json"),dict(total=len(all_rows),prior=len(first)+len(second),
                 remaining=len(rows),source="prepared train split only"))
    print(f"Prepared {len(rows)} remaining samples; no overlap by training row ID.",flush=True)
if __name__=="__main__": main()
