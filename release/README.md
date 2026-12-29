---
language:
- en
license: other
license_name: openmdw-1.1-noncommercial-research
license_link: LICENSE.md
base_model: nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16
base_model_relation: finetune
datasets:
- FinLang/investopedia-instruction-tuning-dataset
pipeline_tag: text-generation
tags:
- gguf
- dory2
- finance
- financial-question-answering
- quantized
---

# Dory2.0-4B-Financial-GGUF

I fine-tuned NVIDIA's Dory2.0-4B for financial question answering, covering topics such as company valuation, financial statements, bond pricing and risk. The project compares the fine-tuned model with the published Qwen2.5-7B-Instruct financial LoRA adapter and explores how much of its performance can be retained after compression.

Dory2 reuses weights over multiple reasoning loops. Its recurrence motivated a quantization method that considers activations across loops, rather than calibrating the first loop alone.

Both GGUF checkpoints contain the same fine-tuned model:

| File | Precision | Size |
|---|---|---:|
| `Dory2.0-4B-Financial-BF16-GGUF.gguf` | BF16 | 8.24 GB |
| `Dory2.0-4B-Financial-Q4-Mixed-GGUF.gguf` | Mixed-precision Q4 | 2.93 GB |

## Dataset and fine-tuning

The [FinLang Investopedia dataset](https://huggingface.co/datasets/FinLang/investopedia-instruction-tuning-dataset) contains question–answer pairs derived from financial articles. I trained directly on these pairs, without providing the source passages as context, to adapt the model's explanations and financial vocabulary.

After deduplication, exclusion of overlapping test questions and an article-group validation split, 169,959 training examples remained before length filtering. I fine-tuned the model using NVIDIA NeMo AutoModel on the Boston University Shared Computing Cluster, applying the supervised LoRA loss only to answer tokens.

| Training setting | Value |
|---|---|
| Base model | NVIDIA Nemotron Labs Dory2.0-4B |
| Precision | BF16 |
| LoRA rank / alpha | 16 / 32 |
| Epochs | 1 |
| Learning rate | 1e-4 |
| Recurrence loops | 2 |
| Maximum sequence length | 2048 |

Before GGUF conversion, I merged each learned LoRA update into its original BF16 weight matrix $W_0$:

$$
W = W_0 + \frac{\alpha}{r}BA,
$$

where $A$ and $B$ are the learned low-rank matrices. The merged model became the starting point for quantization.

## Quantizing a looped language model

### Why conventional calibration is not enough

Dory2 repeatedly applies a shared block to the hidden state. For a loop budget $K$,

$$
h^{(t+1)} = F_\theta\big(h^{(t)};t,K\big), \qquad t=0,\ldots,K-1.
$$

The parameters $\theta$ are shared, but the activations change between loops. Calibrating only the first loop can miss channels that become important later; errors from quantization can also propagate across loops. These are the two issues described in [Quantizing Looped Transformers](https://arxiv.org/abs/2609.30820), which inspired this GGUF adaptation.

### Calibration across reasoning trajectories

To account for later loops, I collect activation statistics at every invocation. Let $x_{K,t,n}$ be the input to a shared projection for token $n$ at loop $t$ under budget $K$. The squared activation sum for channel $j$ is

$$
S_{K,j}=\sum_{t=0}^{K-1}\sum_{n=1}^{N} x_{K,t,n,j}^{2}.
$$

Dory2 conditions on both the loop index and budget, so I calibrate separately at $K\in\{1,2,3,4\}$ using the same training-only corpus. Pooling the raw sums and observation counts gives:

$$
d_j=\frac{\sum_{K=1}^{4}S_{K,j}}{\sum_{K=1}^{4} KN}.
$$

Here, $N$ is the number of token observations per loop; actual counts are recorded per tensor. To see why $d_j$ matters, let $\Delta W=\widehat W-W$ be the weight error. The mean local projection error is

$$
\mathbb E\|\Delta W x\|_2^2
= \operatorname{tr}(\Delta W\,\mathbb E[xx^\top]\,\Delta W^\top)
\;\approx\;\sum_j d_j\|\Delta W_{:,j}\|_2^2.
$$

Larger activation second moments give greater weight to errors in the corresponding channels. I use these diagonal statistics with llama.cpp's importance-matrix quantizer instead of the full GPTQ Hessian used in the paper.

### Mixed-precision weight allocation

Since loop-conditioning, state-update and Gated DeltaProduct alpha/beta matrices directly influence recurrence, I retain selected matrices in FP16 and use Q4_K_M for the remaining weights.

For calibration, I used 16 chunks of 512 tokens per loop budget and verified the observation counts across loops. I compared ordinary quantization, single-budget calibration, trajectory calibration and mixed precision on 128 validation questions:

| Quantization configuration | Size (GB) | Validation BERTScore F1 |
|---|---:|---:|
| BF16 | 8.24 | 0.90561 |
| Q4_K_M, no importance matrix | 2.65 | 0.90592 |
| Q4_K_M, single-budget calibration | 2.65 | 0.90666 |
| Q4_K_M, trajectory calibration | 2.65 | 0.90739 |
| **Q4-Mixed, trajectory calibration + protected tensors** | **2.93** | **0.90766** |
| Q5-Mixed, trajectory calibration + protected tensors | 3.26 | 0.90578 |

Based on validation, I selected Q4-Mixed for release. It averages 5.68 bits per weight, including higher-precision tensors and quantization metadata, and requires no post-quantization fine-tuning.

## Evaluation

I loaded the published [financial LoRA adapter](https://huggingface.co/xczou/qwen2.5-7b-financial-lora) on its original Qwen2.5-7B-Instruct base using NF4, as specified by the author's model card. All three checkpoints were evaluated on the same 256 held-out questions with greedy decoding, a 300-token limit and RoBERTa-large BERTScore F1.

| Model | Checkpoint size (GB) | BERTScore F1 |
|---|---:|---:|
| Qwen2.5-7B-Instruct + Financial LoRA | 15.23 (BF16 base) | 0.90484 |
| Dory2.0-4B Financial BF16 | 8.24 | 0.90197 |
| **Dory2.0-4B Financial Q4-Mixed** | **2.93** | **0.90216** |

Qwen2.5-7B-Instruct has 7.61 billion parameters. Its [BF16 weights](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/main) total 15.23 GB, plus the separate [162 MB LoRA adapter](https://huggingface.co/xczou/qwen2.5-7b-financial-lora/tree/main). Qwen was loaded in NF4 for evaluation; 15.23 GB is not its inference memory.

Dory2 retains essentially the same BERTScore after quantization and scores close to the 7B baseline. BERTScore measures semantic similarity, not factual accuracy. See the [benchmark details](https://github.com/pchintar/FinEdge/tree/cpu-trajectory-quantization#results).

### GPU inference

GPU inference was benchmarked on an NVIDIA L40S with two recurrence loops and a 4096-token context.

| Model | Decode (tokens/s) | Prefill (tokens/s) | Mean latency |
|---|---:|---:|---:|
| BF16 | 58.30 | 807.67 | 656 ms |
| **Q4-Mixed** | **115.99** | **1168.19** | **328 ms** |

The smaller checkpoint nearly doubles GPU decoding throughput while halving response latency.

### CPU inference

CPU inference was benchmarked on an Intel Xeon Gold 6326 using eight threads.

| Model | Peak host RAM (GB) | Decode (tokens/s) | Mean latency |
|---|---:|---:|---:|
| BF16 | 8.84 | 5.57 | 7.13 s |
| **Q4-Mixed** | **3.54** | **11.50** | **3.80 s** |


## Usage

These are merged GGUF checkpoints, not PEFT adapters. They use the [Dory-compatible llama.cpp runtime](https://github.com/shan18/llama.cpp/tree/c7a2009584dce855eb7dece379010e89f1ceb521).

**Build the runtime** (CUDA-enabled Linux; requires Git, CMake and the CUDA toolkit):

```bash
git clone --branch nemotron-academia https://github.com/shan18/llama.cpp.git
cd llama.cpp
git checkout c7a2009584dce855eb7dece379010e89f1ceb521
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF
cmake --build build --target llama-server --parallel 8
```

For CPU-only builds, set `-DGGML_CUDA=OFF` instead. See [NVIDIA's runtime instructions](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF) for other hardware.

**Download and run either checkpoint** (install the `huggingface_hub` package for the `hf` command):

```bash
MODEL=Dory2.0-4B-Financial-Q4-Mixed-GGUF.gguf
hf download pchintar0512/Dory2.0-4B-Financial-GGUF "$MODEL" --local-dir .
./build/bin/llama-server -m "$MODEL" --alias dory \
  -ngl 999 -t 8 -c 4096 -np 1 --cache-ram 0 --jinja \
  --host 127.0.0.1 --port 8080 --no-context-shift \
  --override-kv dory2.num_loops=int:2
```

For BF16, change `MODEL` to `Dory2.0-4B-Financial-BF16-GGUF.gguf`. For CPU inference, replace `-ngl 999` with `-ngl 0 --no-repack`.

**Ask a question** from another terminal using the OpenAI-compatible local API (`pip install openai`):

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="EMPTY")

def ask(question):
    response = client.chat.completions.create(
        model="dory",
        messages=[
            {"role": "system", "content": "You are a financial expert."},
            {"role": "user", "content": question},
        ],
        temperature=0,
        max_tokens=300,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    return response.choices[0].message.content

print(ask("What is working capital?"))
```

## Licensing

The underlying NVIDIA model is licensed under OpenMDW-1.1, and the FinLang dataset under CC BY-NC 4.0. This release is intended for non-commercial research and education. No commercial-use clearance is asserted. See [LICENSE.md](LICENSE.md), the original OpenMDW license, and upstream model card included in this repository.

## References

- F. Ladhak et al. (2026). [One Model to Loop Them All: Elastic Latent Recurrence for Language Models](https://arxiv.org/abs/2610.12582).
- N. Li (2026). [Quantizing Looped Transformers: Feedback Exposure and Calibration Blindness](https://arxiv.org/abs/2609.30820).
- [NVIDIA Nemotron Labs Dory2.0-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16).
- [FinLang Investopedia instruction-tuning dataset](https://huggingface.co/datasets/FinLang/investopedia-instruction-tuning-dataset).
- [Published Qwen2.5-7B financial adapter](https://huggingface.co/xczou/qwen2.5-7b-financial-lora).
- [Training, quantization and benchmark code](https://github.com/pchintar/FinEdge/tree/cpu-trajectory-quantization).
