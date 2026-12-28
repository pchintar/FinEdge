"""NVIDIA's native Dory2 implementation, isolated from Qwen dependencies."""
import os

def turn_eos(tok):
    token=tok.convert_tokens_to_ids("<|im_end|>")
    if token not in (2,11) or tok.convert_ids_to_tokens(token)!="<|im_end|>":
        raise RuntimeError("Unexpected Dory2 chat EOS; inspect the checkpoint tokenizer.")
    return token

def register_dory_config():
    # Transformers does not know that Dory2's layer_types include MLP-only
    # layers. NVIDIA's config overrides the generic validator appropriately.
    from transformers import AutoConfig
    from nemo_automodel.components.models.dory2.config import Dory2Config
    AutoConfig.register("dory2",Dory2Config,exist_ok=True)
    return Dory2Config

def load_dory_tokenizer(name):
    from transformers import AutoTokenizer
    cls=register_dory_config()
    config=cls.from_pretrained(name)
    tok=AutoTokenizer.from_pretrained(name,config=config,trust_remote_code=False)
    tok._finedge_dory=True
    turn_eos(tok)
    if not tok.chat_template:
        raise RuntimeError("Dory2 checkpoint tokenizer has no chat template")
    print(f"Dory2 tokenizer loaded: {type(tok).__name__}; chat EOS={turn_eos(tok)}",flush=True)
    return tok

def load_dory(name):
    import torch
    from transformers import GenerationConfig
    from nemo_automodel import NeMoAutoModelForCausalLM
    from nemo_automodel.components.models.common import BackendConfig
    register_dory_config()
    loops=int(os.environ.get("FINEDGE_DORY_LOOPS","2"))
    if not 1<=loops<=4:
        raise ValueError("Dory2 loops must be in 1..4")
    checkpoint_group=int(os.environ.get("FINEDGE_DORY_CHECKPOINT_GROUP","4"))
    if checkpoint_group<0:
        raise ValueError("Dory2 checkpoint group must be nonnegative")
    model=NeMoAutoModelForCausalLM.from_pretrained(
        name,dtype=torch.bfloat16,
        backend=BackendConfig(attn="sdpa",linear="torch",gated_delta_product="fla",compile_norm=False),
        checkpoint_group_size=checkpoint_group)
    if model.config.model_type!="dory2":
        raise RuntimeError(f"Wrong implementation: {type(model)}")
    model.config.n_recurrent_loops=loops
    model.generation_config=GenerationConfig.from_pretrained(name)
    model=model.to(device="cuda")
    print(f"Dory2 native backend={type(model).__name__}; loops={loops}; GPU={torch.cuda.get_device_name()}",flush=True)
    return model

def dory_targets(model):
    import torch
    # Large mixer projections in physical layers, excluding loop-conditioning
    # low-rank adapters, tiny gates and the embedding/LM head.
    names=[n for n,m in model.named_modules()
           if ".layers." in n and isinstance(m,torch.nn.Linear)
           and min(m.in_features,m.out_features)>=512
           and n.rsplit(".",1)[-1] in
           {"q_proj","k_proj","v_proj","o_proj","z_proj","out_proj","up_proj","down_proj","gate_proj"}]
    if len(names)<52:
        raise RuntimeError(f"Unexpected Dory2 projection layout: {names}")
    print("Dory2 LoRA targets:",names,flush=True)
    return names

def dory_loss(model,inputs,num_items_in_batch=None,answer_only=False):
    if answer_only:
        from speed import answer_only_loss
        return answer_only_loss(model,inputs,num_items_in_batch),None
    import torch.nn.functional as F
    labels=inputs["labels"]
    out=model(**{k:v for k,v in inputs.items() if k!="labels"},use_cache=False)
    shifted=labels[:,1:]
    selected=shifted.ne(-100)
    logits=out.logits[:,:-1][selected].float()
    loss=F.cross_entropy(logits,shifted[selected],reduction="sum")
    denominator=selected.sum() if num_items_in_batch is None else num_items_in_batch
    return loss/denominator,out

def dory_trainer(base):
    # The native loss is an average per microbatch and does not consume
    # Trainer's num_items_in_batch; normalize explicitly over answer tokens.
    import torch.nn.functional as F
    class DoryTrainer(base):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.model_accepts_loss_kwargs=True
        def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None):
            loss,out=dory_loss(model,inputs,num_items_in_batch,
                answer_only=os.environ.get("FINEDGE_DORY_ANSWER_ONLY","0")=="1")
            return (loss,out if out is not None else {"loss":loss}) if return_outputs else loss
    return DoryTrainer

def preflight(model,tok,train,batch,collate):
    import torch
    import torch.nn.functional as F
    from common import encode
    from evaluate import stop_token_ids
    eos=turn_eos(tok)
    stops,_=stop_token_ids(tok,model)
    if eos not in stops:
        raise RuntimeError("Chat-turn EOS missing from generation stop IDs")
    # Confirm non-thinking template and that only the answer + turn EOS is supervised.
    test=encode(tok,{"question":"What is inflation?","answer":"An increase in the price level."})
    if test["labels"][-1]!=eos or any(x!=-100 for x in test["labels"][:len(test["prompt_ids"])]):
        raise RuntimeError("Unexpected Dory2 prompt or EOS masking")
    # Largest real microbatch catches padding and memory issues before training.
    longest=sorted(range(len(train)),key=lambda i:len(train[i]["input_ids"]),reverse=True)[:batch]
    x={k:v.to("cuda") for k,v in collate([train[i] for i in longest],tok).items()}
    model.train()
    with torch.autocast("cuda",dtype=torch.bfloat16):
        loss,o=dory_loss(model,x,answer_only=os.environ.get("FINEDGE_DORY_ANSWER_ONLY","0")=="1")
    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite Dory2 loss")
    loss.backward()
    grads=[p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    if not grads or not all(torch.isfinite(g).all().item() for g in grads) or not any(g.abs().max().item()>0 for g in grads):
        raise RuntimeError("Dory2 LoRA gradient check failed")
    print(f"Dory2 backward PASS; loss={loss.item():.6f}; peak GiB={torch.cuda.max_memory_allocated()/2**30:.2f}",flush=True)
    model.zero_grad(set_to_none=True)
    del o,x,loss,grads
    torch.cuda.empty_cache()
    model.eval()
    with torch.inference_mode():
        ids=torch.tensor([test["prompt_ids"]],device="cuda")
        output=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),
            do_sample=False,max_new_tokens=4,eos_token_id=stops,
            pad_token_id=tok.pad_token_id,use_cache=True)
        if output.shape[1]<=ids.shape[1]:
            raise RuntimeError("Dory2 generation produced no tokens")
    print("Dory2 cached generation PASS; prompt and turn EOS validated.",flush=True)
    model.train()

def probe_gdp():
    """Exercise the same grouped FLA kernel before loading the 4B checkpoint."""
    import torch
    import triton
    from nemo_automodel.components.models.dory2.gdp import gated_delta_product
    print(f"GDP probe: {torch.cuda.get_device_name()}, Triton {triton.__version__}",flush=True)
    torch.manual_seed(42)
    # Dory2: 8 key heads, 96 value heads, 64/32 head dimensions,
    # 3 Householder updates per token, variable-length packed sequences.
    for lengths in ((127,193),(1023,2047)):
        tokens=sum(lengths)
        def leaf(shape, dtype=torch.bfloat16):
            return torch.randn(shape,device="cuda",dtype=dtype).requires_grad_()
        q=leaf((tokens,8,64))
        k=leaf((3*tokens,8,64))
        v=leaf((3*tokens,96,32))
        g=(-torch.rand((tokens,96),device="cuda")).requires_grad_()
        beta=torch.rand((3*tokens,96),device="cuda",dtype=torch.bfloat16).requires_grad_()
        cu=torch.tensor([0,lengths[0],tokens],device="cuda",dtype=torch.int32)
        out,_=gated_delta_product(q,k,v,g,beta,cu,kernel="fla")
        out.float().square().mean().backward()
        torch.cuda.synchronize()
        if not torch.isfinite(out).all() or any(x.grad is None or not torch.isfinite(x.grad).all() for x in (q,k,v,g,beta)):
            raise RuntimeError("Dory2 grouped FLA probe returned nonfinite output or gradient")
        print(f"GDP probe PASS: packed lengths {lengths}",flush=True)
        del q,k,v,g,beta,cu,out
