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

This project explores whether a 4B language model can approach a published 7B financial model on questions about valuation, financial statements, bond pricing and risk, while requiring considerably less memory. I fine-tuned NVIDIA's Dory2.0-4B on Investopedia-derived question–answer pairs, then compressed the resulting model.

Dory2 was a particularly interesting choice: it reuses weights across reasoning loops, reducing the parameter count relative to an unrolled architecture but also allowing quantization errors to propagate between loops. The compression method takes this recurrence into account.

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

Unlike a conventional transformer with distinct layer weights, Dory2 repeatedly applies a shared block to an evolving hidden state. For a loop budget $K$, this can be represented schematically as

$$
h^{(t+1)} = F_\theta\big(h^{(t)};t,K\big), \qquad t=0,\ldots,K-1.
$$

Although $\theta$ remains fixed, the activations change at each loop. Quantization therefore affects every invocation, and calibrating only the first loop can miss channels that become important later. Nux Li describes these issues as calibration blindness and feedback exposure in [Quantizing Looped Transformers](https://arxiv.org/abs/2609.30820). This motivated my adaptation of trajectory calibration to Dory2 and GGUF.

### Calibration across reasoning trajectories

To capture how activations evolve, I collect statistics at every invocation of a shared projection. Let $x_{K,t,n}$ be its input activation for token $n$ at loop $t$ under budget $K$. For channel $j$, the accumulated squared activation is

$$
S_{K,j}=\sum_{t=0}^{K-1}\sum_{n=1}^{N} x_{K,t,n,j}^{2}.
$$

Because Dory2 conditions on the total loop budget as well as the loop index, I run $K\in\{1,2,3,4\}$ separately on the same training-only calibration corpus. I then combine the raw sums and counts into a single importance estimate:

$$
d_j=\frac{\sum_{K=1}^{4}S_{K,j}}{\sum_{K=1}^{4} KN}.
$$

Here, $N$ is the number of token observations per loop; the implementation uses actual recorded counts for each tensor. The resulting $d_j$ estimates channel activity across reasoning trajectories. To see how it informs quantization, let $\Delta W=\widehat W-W$ denote the weight error. The mean local projection error is

$$
\mathbb E\|\Delta W x\|_2^2
= \operatorname{tr}(\Delta W\,\mathbb E[xx^\top]\,\Delta W^\top)
\;\approx\;\sum_j d_j\|\Delta W_{:,j}\|_2^2.
$$

Thus, errors in frequently active channels receive a larger penalty. I pass these diagonal statistics to llama.cpp's importance-matrix quantizer, adapting the paper's calibration principle without computing its full GPTQ Hessian.

### Mixed-precision weight allocation

Even with trajectory-aware calibration, errors in the matrices controlling recurrence can propagate to later steps. I therefore retained selected loop-conditioning, state-update and Gated DeltaProduct alpha/beta matrices in FP16, using Q4_K_M for the remaining weights.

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

I compared both checkpoints with the published [Qwen2.5-7B financial adapter](https://huggingface.co/xczou/qwen2.5-7b-financial-lora) on the same 256 held-out questions, using greedy decoding and a 300-token generation limit. Answer similarity to the reference was measured using RoBERTa-large BERTScore F1.

| Model | Checkpoint size (GB) | BERTScore F1 |
|---|---:|---:|
| Qwen2.5-7B Financial (published adapter) | 15.23 (BF16 base) | 0.90484 |
| Dory2.0-4B Financial BF16 | 8.24 | 0.90197 |
| **Dory2.0-4B Financial Q4-Mixed** | **2.93** | **0.90216** |

The Qwen size refers to its original [BF16 weight files](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/main), totaling 15,231,299,640 bytes without the adapter. Qwen was evaluated in NF4, so the table compares checkpoint storage, not runtime memory.

Dory2 achieves nearly the same BERTScore before and after quantization, with scores close to the 7B baseline. This measures semantic similarity rather than factual accuracy. Detailed statistical results and benchmark settings are available [here](https://github.com/pchintar/FinEdge/tree/cpu-trajectory-quantization#results).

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

Build the [Dory-compatible llama.cpp fork](https://github.com/shan18/llama.cpp/tree/c7a2009584dce855eb7dece379010e89f1ceb521) at revision `c7a2009584dce855eb7dece379010e89f1ceb521`, following NVIDIA's [runtime instructions](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF).

Download either file and launch the server; the following uses the smaller checkpoint.

```bash
MODEL=Dory2.0-4B-Financial-Q4-Mixed-GGUF.gguf
hf download pchintar0512/Dory2.0-4B-Financial-GGUF "$MODEL" --local-dir .
./build/bin/llama-server -m "$MODEL" \
  --alias dory -ngl 999 -t 8 -c 4096 -np 1 \
  -b 512 -ub 512 --cache-ram 0 --jinja \
  --host 127.0.0.1 --port 8080 \
  --override-kv dory2.num_loops=int:2
```

Use `-ngl 0 --no-repack` on a CPU-only build. To reproduce the decoding setup, disable thinking in the chat template and use a temperature of zero.

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dory","messages":[{"role":"system","content":"You are a financial expert."},{"role":"user","content":"What is working capital?"}],"temperature":0,"max_tokens":300,"chat_template_kwargs":{"enable_thinking":false}}'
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
