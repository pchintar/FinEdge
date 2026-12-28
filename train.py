import argparse
import inspect
import math
import time
from pathlib import Path
from common import MODEL, DORY_MODEL, read_rows, write_json, encode, load_model

def collate(rows,tok):
    import torch
    length=max(len(r["input_ids"]) for r in rows)
    length=((length+7)//8)*8
    ids=[]; labels=[]; masks=[]
    pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for r in rows:
        n=length-len(r["input_ids"])
        ids.append(r["input_ids"]+[pad]*n)
        labels.append(r["labels"]+[-100]*n)
        masks.append([1]*len(r["input_ids"])+[0]*n)
    return {k:torch.tensor(v,dtype=torch.long) for k,v in
            [("input_ids",ids),("labels",labels),("attention_mask",masks)]}

def targets(model):
    if model.config.model_type == "dory2":
        from dory_backend import dory_targets
        return dory_targets(model)
    # Exactly these language-model projections, never the vision encoder.
    suffixes={"q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj",
              "in_proj_qkv","in_proj_z","in_proj_a","in_proj_b","in_proj_qkvz","in_proj_ba","out_proj"}
    names=[n for n,m in model.named_modules() if ".layers." in n and
           not any(s in n.lower() for s in ("visual","vision")) and
           n.rsplit(".",1)[-1] in suffixes and
           hasattr(m,"in_features") and hasattr(m,"out_features")]
    if not names:
        raise RuntimeError("No text projection targets found")
    return names

def make_data(rows,tok,max_length):
    from datasets import Dataset
    items=[]
    for r in rows:
        item=encode(tok,r,max_length)
        if item is not None:
            item.pop("prompt_ids")
            items.append(item)
    if not items:
        raise ValueError("No examples fit max length")
    print(f"Retained {len(items)}/{len(rows)} examples",flush=True)
    return Dataset.from_list(items)

def main():
    import torch
    from datasets import Dataset
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, Trainer, TrainingArguments, set_seed
    from peft import LoraConfig, EvaConfig, get_peft_model, initialize_lora_eva_weights, PeftModel, prepare_model_for_kbit_training
    p=argparse.ArgumentParser()
    p.add_argument("--model",default=MODEL)
    p.add_argument("--data",default="data/selected/tshirt.jsonl")
    p.add_argument("--validation",default="data/validation.jsonl")
    p.add_argument("--out",required=True)
    p.add_argument("--init",choices=["eva","vanilla"],default="eva")
    p.add_argument("--quant",action="store_true")
    p.add_argument("--rank",type=int,default=16)
    p.add_argument("--rho",type=float,default=2.)
    p.add_argument("--calibration",type=int,default=512)
    p.add_argument("--batch",type=int,default=2)
    p.add_argument("--grad-accum",type=int,default=8)
    p.add_argument("--max-length",type=int,default=1024)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--epochs",type=float,default=1.)
    p.add_argument("--max-steps",type=int,default=-1)
    p.add_argument("--save-steps",type=int,default=250)
    p.add_argument("--eval-steps",type=int,default=0,help="Periodic validation and restore lowest validation-loss checkpoint")
    p.add_argument("--seed",type=int,default=42)
    restart=p.add_mutually_exclusive_group()
    restart.add_argument("--resume",default=None,help="Resume a Trainer checkpoint and its optimizer/schedule")
    restart.add_argument("--start-adapter",default=None,help="Warm-start an existing adapter with a fresh optimizer/schedule")
    p.add_argument("--gradient-checkpointing",action="store_true")
    p.add_argument("--answer-only-loss",action="store_true")
    p.add_argument("--liger",action="store_true")
    a=p.parse_args()
    is_dory = a.model == DORY_MODEL
    if is_dory and (a.init != "vanilla" or a.quant or a.liger or a.answer_only_loss or a.gradient_checkpointing):
        raise ValueError("Dory2 requires vanilla BF16 LoRA with its native backend/checkpointing.")
    if a.answer_only_loss and (a.liger or a.quant):
        raise ValueError("Use response-only loss separately from Liger and QLoRA.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use a BF16-capable GPU (e.g. A100, A40, L40S, H100).")
    if a.quant and a.init=="eva":
        raise ValueError("The controlled QLoRA baseline uses vanilla initialization.")
    if a.quant and "Qwen3.5" in a.model:
        raise ValueError("4-bit QLoRA is intentionally disabled for Qwen3.5.")
    if a.batch<1 or a.grad_accum<1 or a.calibration<1:
        raise ValueError("Invalid batch or calibration size")
    set_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32=True
    out=Path(a.out)
    if out.exists() and any(out.iterdir()) and not a.resume:
        raise FileExistsError(f"{out} exists; select a fresh --out or pass --resume")
    out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    tok=AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    tok.padding_side="right"
    train=make_data(read_rows(a.data),tok,a.max_length)
    val=make_data(read_rows(a.validation),tok,a.max_length)
    steps_per_epoch=math.ceil(len(train)/(a.batch*a.grad_accum))
    total_steps=a.max_steps if a.max_steps>0 else math.ceil(a.epochs*steps_per_epoch)
    warmup_steps=math.ceil(.03*total_steps)
    cfg=dict(output_dir=str(out),per_device_train_batch_size=a.batch,
             per_device_eval_batch_size=a.batch,gradient_accumulation_steps=a.grad_accum,
             learning_rate=a.lr,num_train_epochs=a.epochs,max_steps=a.max_steps,
             bf16=not a.quant,fp16=a.quant,tf32=True,logging_steps=10,
             save_strategy="steps",save_steps=a.save_steps,save_total_limit=2,
             eval_strategy="no",prediction_loss_only=True,
             warmup_steps=warmup_steps,lr_scheduler_type="cosine",optim="adamw_torch",
             gradient_checkpointing=a.gradient_checkpointing,
             remove_unused_columns=False,report_to="none",seed=a.seed)
    if a.eval_steps<0 or (a.eval_steps and a.save_steps%a.eval_steps):
        raise ValueError("--save-steps must be a multiple of --eval-steps")
    if a.eval_steps:
        cfg.update(eval_strategy="steps",eval_steps=a.eval_steps,load_best_model_at_end=True,
                   metric_for_best_model="eval_loss",greater_is_better=False)
    sig=inspect.signature(TrainingArguments).parameters
    if "group_by_length" in sig: cfg["group_by_length"]=True
    elif "train_sampling_strategy" in sig: cfg["train_sampling_strategy"]="group_by_length"
    if a.liger:
        if "use_liger_kernel" not in sig:
            raise RuntimeError("Installed Transformers lacks Liger integration")
        cfg["use_liger_kernel"]=True
    training_args=TrainingArguments(**cfg)
    model=load_model(a.model,a.quant)
    model.config.use_cache=False
    if hasattr(model.config,"text_config"):
        model.config.text_config.use_cache=False
    if a.quant:
        model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=a.gradient_checkpointing)
    target=targets(model)
    print("Target modules:",len(target),target[:5],flush=True)
    before_init=time.perf_counter()
    if a.resume or a.start_adapter:
        source=a.resume or a.start_adapter
        print(f"Loading trainable adapter from {source}; no EVA recalibration",flush=True)
        model=PeftModel.from_pretrained(model,source,is_trainable=True)
    else:
        kwargs=dict(r=a.rank,lora_alpha=2*a.rank,lora_dropout=0.,
                    target_modules=target,bias="none",task_type="CAUSAL_LM")
        if a.init=="eva":
            kwargs.update(init_lora_weights="eva",eva_config=EvaConfig(rho=a.rho,use_label_mask=True))
        model=get_peft_model(model,LoraConfig(**kwargs),low_cpu_mem_usage=a.init=="eva")
        if a.init=="eva":
            calib=train.shuffle(seed=a.seed).select(range(min(a.calibration,len(train))))
            loader=DataLoader(calib,batch_size=a.batch,collate_fn=lambda r:collate(r,tok))
            initialize_lora_eva_weights(model,loader)
    torch.cuda.synchronize()
    peak_init=torch.cuda.max_memory_allocated()
    init_seconds=time.perf_counter()-before_init
    model.print_trainable_parameters()
    model.train()
    if is_dory:
        from dory_backend import preflight, dory_trainer
        preflight(model,tok,train,a.batch,collate)
        set_seed(a.seed)
        Trainer=dory_trainer(Trainer)
    if a.answer_only_loss:
        from speed import response_trainer
        Trainer=response_trainer(Trainer)
    trainer=Trainer(model=model,args=training_args,train_dataset=train,
                    eval_dataset=val,data_collator=lambda r:collate(r,tok))
    torch.cuda.reset_peak_memory_stats()
    before_train=time.perf_counter()
    result=trainer.train(resume_from_checkpoint=a.resume)
    torch.cuda.synchronize()
    train_seconds=time.perf_counter()-before_train
    peak=torch.cuda.max_memory_allocated()
    metrics=trainer.evaluate()
    trainer.save_model(str(out/"adapter"))
    tok.save_pretrained(out/"adapter")
    train_tokens=sum(len(r["input_ids"]) for r in train)
    answer_tokens=sum(sum(v!=-100 for v in r["labels"]) for r in train)
    report=dict(args=vars(a),gpu=torch.cuda.get_device_name(),train_rows=len(train),
                validation_rows=len(val),train_tokens_per_epoch=train_tokens,
                answer_tokens_per_epoch=answer_tokens,init_seconds=init_seconds,
                train_seconds=train_seconds,total_seconds=time.perf_counter()-start,
                peak_init_gpu_bytes=peak_init,peak_train_gpu_bytes=peak,train_metrics=result.metrics,validation_metrics=metrics,
                best_checkpoint=trainer.state.best_model_checkpoint,best_validation_loss=trainer.state.best_metric,
                trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
                target_modules=target)
    if is_dory:
        report["dory_loops"]=model.config.n_recurrent_loops
    write_json(out/"metrics.json",report)
    print(report)
if __name__=="__main__":
    main()
