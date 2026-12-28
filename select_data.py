import argparse
import math
import random
import time
from pathlib import Path
import numpy as np
from common import read_rows, write_rows, write_json

def sifd_scores(delta, offsets, k):
    # Global token threshold for this perturbation; ties are included.
    absd=np.abs(delta)
    nth=max(0, min(len(absd)-1, int((1-k)*len(absd))))
    threshold=float(np.partition(absd,nth)[nth])
    keep=absd>=threshold
    sums=np.add.reduceat(np.where(keep,delta,0.),offsets[:-1])
    counts=np.add.reduceat(keep.astype(np.int64),offsets[:-1])
    result=np.full(len(counts),np.nan)
    good=counts>0
    result[good]=np.exp(np.clip(-sums[good]/counts[good],-50,50))
    return result,threshold

def hierarchy(scores,budget,gamma):
    # A sample with no selected tokens in a draw has an undefined score.
    # Require two valid draws (or one if M=1); reject mean S-IFD >=1.
    valid=np.isfinite(scores)
    n=valid.sum(axis=0)
    mean=np.divide(np.where(valid,scores,0).sum(axis=0),n,
                   out=np.full(n.shape,np.inf,dtype=float),where=n>0)
    centered=np.where(valid,scores-np.where(np.isfinite(mean),mean,0),0)
    var=np.divide((centered**2).sum(axis=0),n,
                  out=np.full(n.shape,np.inf,dtype=float),where=n>0)
    eligible=np.flatnonzero((n>=min(2,scores.shape[0])) & (mean<1))
    if len(eligible)<budget:
        raise ValueError(f"Only {len(eligible)} valid samples for budget {budget}; reduce budget.")
    shortlist=eligible[np.argsort(-mean[eligible],kind="stable")[:math.ceil(gamma*budget)]]
    chosen=shortlist[np.argsort(var[shortlist],kind="stable")[:budget]]
    return chosen,mean,var

def tokenize(rows,tok,max_length,max_answer):
    qs=tok(["Question: "+r["question"]+"\nAnswer:" for r in rows],
           add_special_tokens=False,truncation=True,max_length=max_length-max_answer-1)["input_ids"]
    ys=tok([" "+r["answer"] for r in rows],add_special_tokens=False,
           truncation=True,max_length=max_answer)["input_ids"]
    return [[tok.bos_token_id or tok.eos_token_id]+q for q in qs],ys

def get_delta(model, qs, ys, alpha, generator, device, torch):
    import torch.nn.functional as F
    pad=model.config.eos_token_id
    b=len(qs); lengths=[len(y) for y in ys]
    xlen=max(len(q)+len(y) for q,y in zip(qs,ys))
    ulen=1+max(lengths)
    cond=torch.full((b,xlen),pad,device=device,dtype=torch.long)
    uncond=torch.full((b,ulen),pad,device=device,dtype=torch.long)
    cm=torch.zeros_like(cond); um=torch.zeros_like(uncond)
    for i,(q,y) in enumerate(zip(qs,ys)):
        cond[i,:len(q)+len(y)]=torch.tensor(q+y,device=device)
        uncond[i,:len(y)+1]=torch.tensor([pad]+y,device=device)
        cm[i,:len(q)+len(y)]=1; um[i,:len(y)+1]=1
    ce=model.transformer.wte(cond); ue=model.transformer.wte(uncond)
    eps=torch.tensor([alpha/math.sqrt((len(q)-1+len(y))*ce.shape[-1])
                      for q,y in zip(qs,ys)],device=device,dtype=torch.float32)
    noise=torch.rand(ce.shape,device=device,generator=generator,dtype=torch.float32)*2-1
    noise=noise*eps[:,None,None]
    noise[:,0]=0
    ce=ce+noise.to(ce.dtype)
    for i,(q,y) in enumerate(zip(qs,ys)):
        ue[i,1:1+len(y)]+=noise[i,len(q):len(q)+len(y)].to(ue.dtype)
    ch=model.transformer(inputs_embeds=ce,attention_mask=cm,use_cache=False).last_hidden_state
    uh=model.transformer(inputs_embeds=ue,attention_mask=um,use_cache=False).last_hidden_state
    ch=torch.cat([ch[i,len(q)-1:len(q)+len(y)-1] for i,(q,y) in enumerate(zip(qs,ys))])
    uh=torch.cat([uh[i,:len(y)] for i,y in enumerate(ys)])
    target=torch.tensor([t for y in ys for t in y],device=device)
    delta=[]
    for start in range(0,len(target),256):
        end=start+256
        lc=F.cross_entropy(model.lm_head(ch[start:end]).float(),target[start:end],reduction="none")
        lu=F.cross_entropy(model.lm_head(uh[start:end]).float(),target[start:end],reduction="none")
        delta.append((lu-lc).cpu().numpy())
    return np.concatenate(delta)

def main():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    p=argparse.ArgumentParser()
    p.add_argument("--train",default="data/train.jsonl")
    p.add_argument("--out",default="data/selected")
    p.add_argument("--budget",type=int,default=50000)
    p.add_argument("--pool-limit",type=int,default=0)
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--perturbations",type=int,default=5)
    p.add_argument("--k",type=float,default=.5)
    p.add_argument("--gamma",type=float,default=2.)
    p.add_argument("--alpha",type=float,default=5.)
    p.add_argument("--max-length",type=int,default=512)
    p.add_argument("--max-answer",type=int,default=256)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("T-SHIRT scoring requires CUDA for this run")
    if not (0<a.k<=1 and a.gamma>=1 and a.perturbations>=1 and a.max_length>a.max_answer+1 and a.budget>0 and a.alpha>=0):
        raise ValueError("Invalid selection parameters")
    start=time.perf_counter()
    rows=read_rows(a.train)
    random.Random(a.seed).shuffle(rows)
    if a.pool_limit:
        rows=rows[:a.pool_limit]
    tok=AutoTokenizer.from_pretrained("openai-community/gpt2")
    model=AutoModelForCausalLM.from_pretrained("openai-community/gpt2",dtype=torch.bfloat16).cuda().eval()
    qs,ys=tokenize(rows,tok,a.max_length,a.max_answer)
    keep=[i for i,y in enumerate(ys) if y]
    rows,qs,ys=([x[i] for i in keep] for x in (rows,qs,ys))
    offsets=np.r_[0,np.cumsum([len(y) for y in ys],dtype=np.int64)]
    if a.budget>len(rows):
        raise ValueError("Budget exceeds candidate count")
    order=sorted(range(len(rows)),key=lambda i:len(qs[i])+len(ys[i]))
    generator=torch.Generator(device="cuda").manual_seed(a.seed)
    scores=[]; thresholds=[]
    with torch.inference_mode():
        for m in range(a.perturbations):
            delta=np.empty(offsets[-1],dtype=np.float32)
            for j in range(0,len(rows),a.batch_size):
                ids=order[j:j+a.batch_size]
                d=get_delta(model,[qs[i] for i in ids],[ys[i] for i in ids],
                            a.alpha,generator,"cuda",torch)
                cursor=0
                for i in ids:
                    n=len(ys[i]); delta[offsets[i]:offsets[i+1]]=d[cursor:cursor+n]; cursor+=n
                if j%(a.batch_size*200)==0:
                    print(f"draw={m+1}/{a.perturbations} processed={j+len(ids)}/{len(rows)}",flush=True)
            score,thr=sifd_scores(delta,offsets,a.k)
            scores.append(score); thresholds.append(thr)
            print(f"draw={m+1} threshold={thr:.5f}",flush=True)
    chosen,mean,var=hierarchy(np.stack(scores),a.budget,a.gamma)
    rng=random.Random(a.seed+1)
    random_ids=rng.sample(range(len(rows)),a.budget)
    out=Path(a.out)
    write_rows(out/"tshirt.jsonl",[rows[i] for i in chosen])
    write_rows(out/"random.jsonl",[rows[i] for i in random_ids])
    write_rows(out/"pool.jsonl",rows)
    torch.cuda.synchronize()
    write_json(out/"selection.json",dict(args=vars(a),pool=len(rows),budget=len(chosen),
               thresholds=thresholds,elapsed_seconds=time.perf_counter()-start,
               peak_gpu_bytes=torch.cuda.max_memory_allocated(),gpu=torch.cuda.get_device_name(),
               selected_mean=float(mean[chosen].mean()),selected_variance=float(var[chosen].mean())))
if __name__=="__main__":
    main()
