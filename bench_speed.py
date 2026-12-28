"""Compare identical forward/backward workloads on the existing pilot adapter."""
import argparse
import importlib.metadata as md
import random
import time
from pathlib import Path
from common import MODEL, read_rows, write_json, load_model, encode
from train import collate
from speed import answer_only_loss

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
    norm=float(base_grad.norm())
    rel=float((base_grad-new_grad).norm())/max(norm,1e-12)
    cosine=float(torch.nn.functional.cosine_similarity(base_grad,new_grad,dim=0))
    gate=dict(stock_loss=base_loss,answer_loss=new_loss,abs_loss_delta=abs(base_loss-new_loss),
              gradient_rel_l2=rel,gradient_cosine=cosine)
    gate["passed"]=gate["abs_loss_delta"]<=.005 and rel<=.03 and cosine>=.999
    print("Correctness:",gate,flush=True)
    del new_grad
    results=[]
    cases=[(2,True,"stock"),(2,False,"stock"),(4,False,"stock"),(8,False,"stock"),(16,False,"stock")]
    if gate["passed"]:
        cases.extend((b,False,"answer") for b in (2,4,8,16))
    for batch,ckpt,mode in cases:
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        if ckpt: model.gradient_checkpointing_enable()
        else: model.gradient_checkpointing_disable()
        try:
            check_loss,check_grad=iteration(batch,mode,True)
            check_rel=float((base_grad-check_grad).norm())/max(norm,1e-12)
            check_cos=float(torch.nn.functional.cosine_similarity(base_grad,check_grad,dim=0))
            del check_grad
            equivalent=abs(check_loss-base_loss)<=.005 and check_rel<=.03 and check_cos>=.999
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
                        gradient_rel_l2=check_rel,gradient_cosine=check_cos,equivalent=equivalent)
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
    print("Fastest equivalent:",best,flush=True)
    write_json(a.out,dict(best=best,gpu=torch.cuda.get_device_name(),args=vars(a),packages=packages,
                          input_tokens=tokens,answer_tokens=n,correctness=gate,results=results,
                          note="Forward/backward only; no optimizer update; use actual training timing for final claim."))
if __name__=="__main__": main()
