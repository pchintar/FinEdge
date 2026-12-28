"""Compare identical forward/backward workloads on the existing pilot adapter."""
import argparse
import importlib.metadata as md
import random
import time
from pathlib import Path
from common import MODEL, read_rows, write_json, load_model, encode
from train import collate
from speed import answer_only_loss

def gradient_stats(ref,other):
    import torch
    import math
    rr=oo=ro=dd=0.
    for i in range(0,ref.numel(),1_000_000):
        x=ref[i:i+1_000_000].double()
        y=other[i:i+1_000_000].double()
        rr+=float(torch.dot(x,x))
        oo+=float(torch.dot(y,y))
        ro+=float(torch.dot(x,y))
        d=x-y
        dd+=float(torch.dot(d,d))
    if rr==0 or oo==0:
        raise ValueError("Zero gradient; cannot compare directions")
    return math.sqrt(dd/rr),max(-1.,min(1.,ro/math.sqrt(rr*oo)))

def main():
    import torch
    from transformers import AutoTokenizer, set_seed
    from peft import PeftModel
    p=argparse.ArgumentParser()
    p.add_argument("--adapter",default="runs/pilot_eva/adapter")
    p.add_argument("--data",default="data/pilot/tshirt.jsonl")
    p.add_argument("--out",default="runs/speed_bench.json")
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--warmup",type=int,default=1)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--batch-sizes",type=int,nargs="+",default=[2,4,8,16])
    a=p.parse_args()
    set_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32=True
    tok=AutoTokenizer.from_pretrained(MODEL)
    rows=[encode(tok,r,1024) for r in read_rows(a.data)]
    rows=[r for r in rows if r is not None]
    rows=sorted(random.Random(a.seed).sample(rows,16),key=lambda r:len(r["input_ids"]))
    model=PeftModel.from_pretrained(load_model(MODEL),a.adapter,is_trainable=True)
    model.train()
    model.config.use_cache=False
    model.enable_input_require_grads()
    n=sum(sum(x!=-100 for x in r["labels"][1:]) for r in rows)
    tokens=sum(len(r["input_ids"]) for r in rows)
    params=[v for v in model.parameters() if v.requires_grad]
    def iteration(batch,mode,grad=False):
        model.zero_grad(set_to_none=True)
        loss_total=0.
        for i in range(0,len(rows),batch):
            x={k:v.cuda() for k,v in collate(rows[i:i+batch],tok).items()}
            with torch.autocast("cuda",dtype=torch.bfloat16):
                if mode=="answer":
                    loss=answer_only_loss(model,x,n)
                else:
                    count=x["labels"][:,1:].ne(-100).sum()
                    loss=model(**x,use_cache=False).loss*count/n
            loss.backward()
            loss_total+=loss.detach()
        torch.cuda.synchronize()
        g=torch.cat([v.grad.detach().float().flatten() if v.grad is not None else torch.zeros_like(v,dtype=torch.float32).flatten() for v in params]).cpu() if grad else None
        return float(loss_total),g
    model.gradient_checkpointing_disable()
    base_loss,base_grad=iteration(2,"stock",True)
    new_loss,new_grad=iteration(2,"answer",True)
    rel,cosine=gradient_stats(base_grad,new_grad)
    gate=dict(stock_loss=base_loss,answer_loss=new_loss,abs_loss_delta=abs(base_loss-new_loss),
              gradient_rel_l2=rel,gradient_cosine=cosine)
    gate["passed"]=gate["abs_loss_delta"]<=.005 and rel<=.03 and cosine>=.999
    print("Correctness:",gate,flush=True)
    del new_grad
    results=[]
    if any(b<1 or 16%b for b in a.batch_sizes):
        raise ValueError("Every batch size must divide 16")
    cases=[(2,True,"stock")]
    for b in a.batch_sizes:
        cases.append((b,False,"stock"))
        if gate["passed"]: cases.append((b,False,"answer"))
    stock_ref=None
    for batch,ckpt,mode in cases:
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        if ckpt: model.gradient_checkpointing_enable()
        else: model.gradient_checkpointing_disable()
        try:
            check_loss,check_grad=iteration(batch,mode,True)
            check_rel,check_cos=gradient_stats(base_grad,check_grad)
            if mode=="stock" and not ckpt:
                stock_ref=(batch,check_loss,check_grad)
            same_rel=same_cos=same_delta=None
            if mode=="answer":
                if stock_ref is None or stock_ref[0]!=batch:
                    raise RuntimeError("No matching stock reference")
                same_rel,same_cos=gradient_stats(stock_ref[2],check_grad)
                same_delta=abs(check_loss-stock_ref[1])
            del check_grad
            equivalent=(abs(check_loss-base_loss)<=.005 and check_rel<=.03 and check_cos>=.999)
            same_shape_pass=(same_delta<=.005 and same_rel<=.03 and same_cos>=.999) if mode=="answer" else None
            for _ in range(a.warmup): iteration(batch,mode)
            torch.cuda.reset_peak_memory_stats()
            times=[]
            for _ in range(a.repeats):
                start=time.perf_counter()
                loss,_=iteration(batch,mode)
                times.append(time.perf_counter()-start)
            import statistics
            sec=statistics.median(times)
            result=dict(batch=batch,checkpointing=ckpt,mode=mode,seconds=sec,
                        examples_per_second=16/sec,tokens_per_second=tokens/sec,
                        peak_gib=torch.cuda.max_memory_allocated()/2**30,loss=loss,
                        gradient_rel_l2=check_rel,gradient_cosine=check_cos,equivalent=equivalent,
                        same_shape_loss_delta=same_delta,same_shape_gradient_rel_l2=same_rel,
                        same_shape_gradient_cosine=same_cos,same_shape_pass=same_shape_pass)
        except torch.OutOfMemoryError:
            result=dict(batch=batch,checkpointing=ckpt,mode=mode,error="CUDA OOM")
        results.append(result)
        print(result,flush=True)
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
    packages={}
    for name in ("transformers","peft","torch","flash-linear-attention","causal-conv1d","kernels","liger-kernel","triton"):
        try: packages[name]=md.version(name)
        except md.PackageNotFoundError: packages[name]=None
    valid=[r for r in results if r.get("equivalent")]
    best=max(valid,key=lambda r:r["tokens_per_second"]) if valid else None
    print("Fastest within cross-batch numerical gate:",best,flush=True)
    print("Cross-batch differences are separate from same-shape response-only correctness.",flush=True)
    write_json(a.out,dict(best=best,gpu=torch.cuda.get_device_name(),args=vars(a),packages=packages,
                          input_tokens=tokens,answer_tokens=n,correctness=gate,results=results,
                          note="Forward/backward only; no optimizer update. Cross-shape BF16 reductions can differ; same-shape comparisons isolate the response-only loss change. Use actual training and held-out validation for final claim."))
if __name__=="__main__": main()
