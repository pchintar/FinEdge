"""GPU-only Dory2 throughput/equivalence benchmark; never updates training weights."""
import argparse
import gc
import time
import json
from pathlib import Path
from statistics import mean

def main():
    import numpy as np
    import pyarrow.compute as pc
    import torch
    from transformers import set_seed
    from peft import LoraConfig,get_peft_model
    from common import DORY_MODEL,load_tokenizer,load_model,read_rows
    from train import make_data,collate
    from dory_backend import dory_targets,dory_loss
    p=argparse.ArgumentParser()
    p.add_argument("--data",default="data/train.jsonl")
    p.add_argument("--out",required=True)
    a=p.parse_args()
    set_seed(42)
    torch.backends.cuda.matmul.allow_tf32=True
    tok=load_tokenizer(DORY_MODEL)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    train=make_data(read_rows(a.data),tok,2048)
    lengths=np.asarray(pc.list_value_length(train.data.column("input_ids")).to_pylist())
    order=np.argsort(lengths)
    groups=[]
    for quantile in (.25,.50,.90):
        start=min(int(len(order)*quantile),len(order)-16)
        groups.append([train[int(i)] for i in order[start:start+16]])
    worst=[train[int(i)] for i in order[-16:]]
    model=load_model(DORY_MODEL)
    model.config.use_cache=False
    model=get_peft_model(model,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.,
                       target_modules=dory_targets(model),bias="none",task_type="CAUSAL_LM"))
    core=model.get_base_model().model
    model.train()
    params=[p for p in model.parameters() if p.requires_grad]
    def clear():
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
    def run(rows,batch,group,answer,gradient=False):
        core.checkpoint_group_size=group
        model.zero_grad(set_to_none=True)
        denom=sum(sum(t!=-100 for t in row["labels"][1:]) for row in rows)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        total=0.
        for i in range(0,len(rows),batch):
            x={k:v.to("cuda") for k,v in collate(rows[i:i+batch],tok).items()}
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss,_=dory_loss(model,x,denom,answer_only=answer)
            loss.backward()
            total+=float(loss.detach())
            del x,loss,_
        torch.cuda.synchronize()
        seconds=time.perf_counter()-start
        peak=torch.cuda.max_memory_allocated()/2**30
        if not np.isfinite(total):
            raise RuntimeError("Nonfinite loss")
        grad=None
        if gradient:
            grad=torch.cat([(p.grad.detach().float().flatten().cpu() if p.grad is not None
                             else torch.zeros(p.numel())) for p in params])
            if not torch.isfinite(grad).all():
                raise RuntimeError("Nonfinite gradient")
        model.zero_grad(set_to_none=True)
        return seconds,peak,total,grad
    modes=[(2,4,False),(4,0,True),(8,0,True),(16,0,True),(8,4,True),(16,4,True)]
    results=[]
    refgrad=None
    ref_loss=None
    for batch,group,answer in modes:
        try:
            clear()
            # First invocation warms the exact mode, then compare same 16 examples.
            run(groups[1],batch,group,answer)
            _,peak,loss,grad=run(groups[1],batch,group,answer,True)
            if refgrad is None:
                refgrad,ref_loss=grad,loss
            rel=float(torch.linalg.vector_norm(grad-refgrad)/torch.linalg.vector_norm(refgrad).clamp_min(1e-12))
            cosine=float(torch.nn.functional.cosine_similarity(grad,refgrad,dim=0))
            delta=abs(loss-ref_loss)
            passed=bool(delta<=.01 and rel<=.05 and cosine>=.998)
            del grad
            # Time identical groups, with two repeats after each shape warmup.
            times=[]
            peaks=[peak]
            for rows in groups:
                run(rows,batch,group,answer)
                for _ in range(2):
                    sec,mem,_,_=run(rows,batch,group,answer)
                    times.append(sec)
                    peaks.append(mem)
            # Check worst case: same 16 longest rows, all microbatches included.
            clear()
            _,worst_peak,_,_=run(worst,batch,group,answer)
            passed=passed and worst_peak<=70
            row=dict(batch=batch,grad_accum=16//batch,checkpoint_group=group,answer_only=answer,
                     seconds_per_step=mean(times),peak_gib=max(peaks),worst_peak_gib=worst_peak,
                     loss=loss,loss_delta=delta,gradient_rel_l2=rel,gradient_cosine=cosine,passed=passed)
        except torch.cuda.OutOfMemoryError as exc:
            row=dict(batch=batch,checkpoint_group=group,answer_only=answer,passed=False,error="CUDA OOM")
        print(json.dumps(row),flush=True)
        results.append(row)
        clear()
    valid=[r for r in results if r["passed"]]
    best=min(valid,key=lambda r:r["seconds_per_step"]) if valid else None
    if best:
        best=dict(best,speedup=results[0]["seconds_per_step"]/best["seconds_per_step"])
    report=dict(gpu=torch.cuda.get_device_name(),rows=len(train),results=results,best=best)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    Path(a.out).write_text(json.dumps(report,indent=2)+"\n")
    print("Best verified:",best,flush=True)
if __name__=="__main__":
    main()
