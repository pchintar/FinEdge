import argparse
import gc
import math
import time
from pathlib import Path
import numpy as np
from common import MODEL, DORY_MODEL, BASELINE, ADAPTER, read_rows, write_rows, write_json, encode, load_model

def stop_token_ids(tok, model):
    # Chat-turn EOS can differ from the base model's document EOS.
    default=getattr(model.generation_config,"eos_token_id",None)
    ids=[] if default is None else ([default] if isinstance(default,int) else list(default))
    if tok.eos_token_id is not None:
        ids.append(tok.eos_token_id)
    turn=tok.get_vocab().get("<|im_end|>")
    if turn is not None:
        ids.append(turn)
    ids=sorted(set(int(i) for i in ids))
    if not ids:
        raise RuntimeError("No EOS token found")
    return ids,default

def split_at_stop(seq, eos_ids):
    stops=set(eos_ids)
    for i,token in enumerate(seq):
        if token in stops:
            return seq[:i],token
    return seq,None

def score_model(name,adapter,rows,quant,batch,max_length,max_new,seed):
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, set_seed
    from peft import PeftModel
    if name == DORY_MODEL:
        # Native recurrence cache expects unpadded incremental forwards.
        batch=1
    set_seed(seed)
    tok=AutoTokenizer.from_pretrained(name)
    pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    tok.padding_side="left"
    model=load_model(name,quant)
    if adapter:
        model=PeftModel.from_pretrained(model,adapter)
    model.eval()
    eos_ids,default_eos=stop_token_ids(tok,model)
    print(f'{name}: generation EOS {default_eos}; tokenizer EOS {tok.eos_token_id}; explicit stop IDs {eos_ids}',flush=True)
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
                       max_new_tokens=max_new,pad_token_id=pad,eos_token_id=eos_ids,use_cache=True)
            continuations=[split_at_stop(row,eos_ids) for row in generated[:,length:].tolist()]
            pred=tok.batch_decode([seq for seq,_ in continuations],skip_special_tokens=True)
            for r,answer,loss,n,(seq,stop) in zip(rs,pred,nll,nt,continuations):
                out.append(dict(id=r["id"],prediction=answer.strip(),reference=r["answer"],
                                nll=loss,tokens=n,reference_bytes=len(r["answer"].encode("utf-8")),
                                generated_tokens=len(seq),stop_token_id=stop,
                                reached_limit=stop is None and len(seq)>=max_new))
            print(f"{name}: {min(j+batch,len(rows))}/{len(rows)}",flush=True)
    torch.cuda.synchronize()
    runtime=time.perf_counter()-start
    peak=torch.cuda.max_memory_allocated()
    del model,tok
    gc.collect();torch.cuda.empty_cache()
    return out,runtime,peak,eos_ids,default_eos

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
        records,sec,peak,eos,default_eos=score_model(name,adapter,rows,quant,a.batch,a.max_length,a.max_new_tokens,a.seed)
        results[label]=records
        write_rows(out/f"{label}_unscored.jsonl",records)
        nll=sum(r["nll"] for r in records); nt=sum(r["tokens"] for r in records)
        nb=sum(r["reference_bytes"] for r in records)
        details[label]=dict(model=name,adapter=adapter,quantized=quant,n=len(records),
                           perplexity=math.exp(min(700,nll/nt)),bits_per_byte=nll/(math.log(2)*nb),
                           eval_seconds=sec,peak_gpu_bytes=peak,explicit_eos_ids=eos,default_eos_ids=default_eos,
                           stopped_at_eos=sum(r["stop_token_id"] is not None for r in records),
                           reached_max_tokens=sum(r["reached_limit"] for r in records),
                           mean_generated_tokens=sum(r["generated_tokens"] for r in records)/len(records),
                           mean_prediction_words=sum(len(r["prediction"].split()) for r in records)/len(records))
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
