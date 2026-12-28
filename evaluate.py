import argparse
import gc
import math
import time
from pathlib import Path
import numpy as np
from common import MODEL, BASELINE, ADAPTER, read_rows, write_rows, write_json, encode, load_model

def score_model(name,adapter,rows,quant,batch,max_length,max_new,seed):
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, set_seed
    from peft import PeftModel
    set_seed(seed)
    tok=AutoTokenizer.from_pretrained(name)
    pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    tok.padding_side="left"
    model=load_model(name,quant)
    if adapter:
        model=PeftModel.from_pretrained(model,adapter)
    model.eval()
    out=[]
    start=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for j in range(0,len(rows),batch):
            rs=rows[j:j+batch]
            enc=[encode(tok,r,max_length,False) for r in rs]
            if any(x is None for x in enc):
                raise ValueError("Evaluation example exceeds max-length; increase it (do not drop test rows).")
            # Right pad for teacher-forced answer NLL; score answer tokens only.
            length=max(len(x["input_ids"]) for x in enc)
            ids=torch.tensor([x["input_ids"]+[pad]*(length-len(x["input_ids"])) for x in enc],device="cuda")
            mask=torch.tensor([[1]*len(x["input_ids"])+[0]*(length-len(x["input_ids"])) for x in enc],device="cuda")
            logits=model(input_ids=ids,attention_mask=mask,use_cache=False).logits
            nll=[]; nt=[]
            for i,x in enumerate(enc):
                st=len(x["prompt_ids"]); end=len(x["input_ids"])
                target=ids[i,st:end]
                nll.append(float(F.cross_entropy(logits[i,st-1:end-1].float(),target,reduction="sum")))
                nt.append(end-st)
            del logits,ids,mask
            # Left pad for decoder-only batch generation. The prompt contains the
            # non-thinking template for Qwen3.5, by explicit design.
            length=max(len(x["prompt_ids"]) for x in enc)
            ids=torch.tensor([[pad]*(length-len(x["prompt_ids"]))+x["prompt_ids"] for x in enc],device="cuda")
            mask=torch.tensor([[0]*(length-len(x["prompt_ids"]))+[1]*len(x["prompt_ids"]) for x in enc],device="cuda")
            generated=model.generate(input_ids=ids,attention_mask=mask,do_sample=False,
                       max_new_tokens=max_new,pad_token_id=pad,use_cache=True)
            pred=tok.batch_decode(generated[:,length:],skip_special_tokens=True)
            for r,answer,loss,n in zip(rs,pred,nll,nt):
                out.append(dict(id=r["id"],prediction=answer.strip(),reference=r["answer"],
                                nll=loss,tokens=n,reference_bytes=len(r["answer"].encode("utf-8"))))
            print(f"{name}: {min(j+batch,len(rows))}/{len(rows)}",flush=True)
    torch.cuda.synchronize()
    runtime=time.perf_counter()-start
    peak=torch.cuda.max_memory_allocated()
    del model,tok
    gc.collect();torch.cuda.empty_cache()
    return out,runtime,peak

def bootstrap(a,b,seed=42):
    a,b=np.asarray(a),np.asarray(b); d=a-b
    rng=np.random.default_rng(seed)
    samples=np.concatenate([rng.choice(d,(min(100,5000-i),len(d)),replace=True).mean(axis=1) for i in range(0,5000,100)])
    return dict(delta=float(d.mean()),ci95=[float(v) for v in np.quantile(samples,[.025,.975])])

def main():
    import torch
    from bert_score import BERTScorer
    p=argparse.ArgumentParser()
    p.add_argument("--model",default=MODEL)
    p.add_argument("--adapter",default=None)
    p.add_argument("--data",default="data/test.jsonl")
    p.add_argument("--out",required=True)
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--batch",type=int,default=2)
    p.add_argument("--max-length",type=int,default=2048)
    p.add_argument("--max-new-tokens",type=int,default=300)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--no-baseline",action="store_true")
    p.add_argument("--baseline-bf16",action="store_true")
    a=p.parse_args()
    rows=read_rows(a.data)
    if a.limit: rows=rows[:a.limit]
    if not rows: raise ValueError("Empty evaluation split")
    out=Path(a.out)
    out.mkdir(parents=True,exist_ok=True)
    specs=[("ours",a.model,a.adapter,False)]
    if not a.no_baseline: specs.append(("published",BASELINE,ADAPTER,not a.baseline_bf16))
    results={}; details={}
    for label,name,adapter,quant in specs:
        records,sec,peak=score_model(name,adapter,rows,quant,a.batch,a.max_length,a.max_new_tokens,a.seed)
        results[label]=records
        nll=sum(r["nll"] for r in records); nt=sum(r["tokens"] for r in records)
        nb=sum(r["reference_bytes"] for r in records)
        details[label]=dict(model=name,adapter=adapter,quantized=quant,n=len(records),
                           perplexity=math.exp(min(700,nll/nt)),bits_per_byte=nll/(math.log(2)*nb),
                           eval_seconds=sec,peak_gpu_bytes=peak)
    scorer=BERTScorer(lang="en",model_type="roberta-large",rescale_with_baseline=False,device="cuda")
    for label,records in results.items():
        _,_,f=scorer.score([r["prediction"] for r in records],[r["reference"] for r in records],batch_size=16)
        for r,v in zip(records,f.tolist()): r["bertscore_f1"]=v
        details[label]["bertscore_f1"]=float(f.mean())
        write_rows(out/f"{label}.jsonl",records)
    comparison={}
    if "published" in results:
        comparison=bootstrap([r["bertscore_f1"] for r in results["ours"]],
                             [r["bertscore_f1"] for r in results["published"]],a.seed)
    report=dict(args=vars(a),metrics=details,paired_bertscore=comparison,
                note="PPL is tokenizer-dependent; BPB is normalized by reference UTF-8 bytes; BERTScore is semantic similarity, not factual accuracy.")
    write_json(out/"results.json",report)
    print(report)
if __name__=="__main__":
    main()
