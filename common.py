import hashlib
import json
import re
from pathlib import Path

DATASET = "FinLang/investopedia-instruction-tuning-dataset"
MODEL = "Qwen/Qwen3.5-9B"
DORY_MODEL = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
BASELINE = "Qwen/Qwen2.5-7B-Instruct"
ADAPTER = "xczou/qwen2.5-7b-financial-lora"
SYSTEM = "You are a financial expert."

def read_rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def write_rows(path, rows):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

def write_json(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")

def norm(s):
    return re.sub(r"\s+", " ", str(s).strip()).casefold()

def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()

def messages(q):
    return [{"role":"system","content":SYSTEM},{"role":"user","content":q}]

def encode(tok, row, max_length=1024, include_eos=True):
    prompt = tok.apply_chat_template(messages(row["question"]), tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False)
    p = tok.encode(prompt, add_special_tokens=False)
    a = tok.encode(row["answer"], add_special_tokens=False)
    if not a:
        raise ValueError("Empty tokenized answer")
    if tok.eos_token_id is None:
        raise ValueError("Tokenizer has no EOS")
    if include_eos:
        eos = tok.eos_token_id
        if getattr(tok,"_finedge_dory",False) or "dory2.0" in str(getattr(tok,"name_or_path","")).lower():
            from dory_backend import turn_eos
            eos = turn_eos(tok)
        a += [eos]
    if len(p) + len(a) > max_length:
        return None
    return {"input_ids":p+a,"labels":[-100]*len(p)+a,"prompt_ids":p}

def load_tokenizer(name):
    if name == DORY_MODEL:
        from dory_backend import load_dory_tokenizer
        return load_dory_tokenizer(name)
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name)

def load_model(name, quant=False):
    if name == DORY_MODEL:
        if quant:
            raise ValueError("Dory2 uses BF16, not QLoRA.")
        from dory_backend import load_dory
        return load_dory(name)
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoConfig, BitsAndBytesConfig
    cfg = AutoConfig.from_pretrained(name)
    kwargs = dict(dtype=torch.bfloat16, device_map={"":0}, attn_implementation="sdpa")
    if quant:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
        kwargs["dtype"] = torch.float16
    cls = AutoModelForImageTextToText if hasattr(cfg,"vision_config") else AutoModelForCausalLM
    return cls.from_pretrained(name, **kwargs)
