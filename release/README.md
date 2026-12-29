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

Understanding finance requires familiarity with concepts such as company valuation, financial statements, bond pricing, interest rates and risk. This project adapts NVIDIA's Dory2.0-4B to answer questions about these concepts using instruction–response pairs derived from Investopedia articles. The objective was to see how closely a smaller, domain-adapted model could approach a published 7B financial model, and whether it could retain that performance after quantization.

Dory2 was particularly interesting for this experiment because its architecture allows a single set of weights to be reused over multiple reasoning loops. This saves parameters, but also introduces a different challenge when quantizing the model: errors in a shared projection can propagate through subsequent loops.

Two versions of the same fine-tuned checkpoint are available, both in GGUF format.

| File | Precision | Size |
|---|---|---:|
| `Dory2.0-4B-Financial-BF16-GGUF.gguf` | BF16 | 8.24 GB |
| `Dory2.0-4B-Financial-Q4-Mixed-GGUF.gguf` | Mixed-precision Q4 | 2.93 GB |

## Dataset and fine-tuning

I used the [FinLang Investopedia instruction-tuning dataset](https://huggingface.co/datasets/FinLang/investopedia-instruction-tuning-dataset), which contains questions and answers generated from financial articles, alongside the corresponding source passages. Rather than using the passages as retrieval context, I trained the model directly on the question–answer pairs so that it would learn the terminology and explanations used in the domain.

After removing duplicates and training questions that overlapped with the test split, I separated validation examples by article group. The resulting training split contained 169,959 examples before sequence-length filtering. The official test set was kept separate from fine-tuning and calibration.

Fine-tuning was performed with NVIDIA NeMo AutoModel on the Boston University Shared Computing Cluster. I used answer-only supervised LoRA, meaning the training loss was computed over the response tokens rather than the instruction.

| Training setting | Value |
|---|---|
| Base model | NVIDIA Nemotron Labs Dory2.0-4B |
| Precision | BF16 |
| LoRA rank / alpha | 16 / 32 |
| Epochs | 1 |
| Learning rate | 1e-4 |
| Recurrence loops | 2 |
| Maximum sequence length | 2048 |

The learned LoRA update was merged into the original BF16 weights before GGUF conversion. For an adapted projection with base weight matrix $W_0$, the merged weight is

$$
W = W_0 + \frac{\alpha}{r}BA,
$$

where $A$ and $B$ are the learned low-rank matrices. Both released checkpoints therefore contain the fine-tuned weights; neither requires loading a separate adapter.

## Quantizing a looped language model

### Why conventional calibration is not enough

In a conventional transformer, each layer has its own weights. In Dory2, a recurrent block is applied repeatedly to the evolving hidden state. Schematically, for a chosen loop budget $K$,

$$
h^{(t+1)} = F_\theta\big(h^{(t)};t,K\big), \qquad t=0,\ldots,K-1.
$$

Here, the parameters $\theta$ are shared, while the hidden state and loop conditioning change. Replacing the original weights with quantized weights affects every invocation of the block, not just the first. A calibration pass that observes only the first loop may therefore assign low importance to input channels that become useful later in the recurrence.

This is closely related to the calibration blindness and feedback exposure described by Nux Li in [Quantizing Looped Transformers](https://arxiv.org/abs/2609.30820). I adapted those ideas to Dory2 and the GGUF quantization workflow.

### Calibration across reasoning trajectories

Let $x_{K,t,n}$ denote the input activation of a shared linear projection for token $n$, on loop $t$ of a run with budget $K$. For each input channel $j$, I accumulate the squared activations,

$$
S_{K,j}=\sum_{t=0}^{K-1}\sum_{n=1}^{N} x_{K,t,n,j}^{2}.
$$

I repeat this for $K\in\{1,2,3,4\}$, using the same training-only calibration corpus and token budget at each setting. Rather than averaging four already-normalized matrices, I combine the raw sums and observation counts:

$$
d_j=\frac{\sum_{K=1}^{4}S_{K,j}}{\sum_{K=1}^{4} KN}.
$$

This expression applies to a shared projection observed once per loop; the implementation uses the actual recorded counts for each tensor. The resulting importance matrix describes input activity across the different reasoning trajectories. Running separate budgets matters because Dory2 conditions its computation on the total number of loops, not just the current loop index.

To understand why these statistics are useful, consider quantizing $W$ to $\widehat W$ and writing $\Delta W=\widehat W-W$. The mean local projection error is

$$
\mathbb E\|\Delta W x\|_2^2
= \operatorname{tr}(\Delta W\,\mathbb E[xx^\top]\,\Delta W^\top)
\;\approx\;\sum_j d_j\|\Delta W_{:,j}\|_2^2.
$$

The diagonal approximation gives higher importance to channels that repeatedly carry larger activations. I pass these statistics to llama.cpp's native importance-matrix quantizer. This is not the full Hessian GPTQ algorithm used in Li's paper; it is a lightweight adaptation using GGUF's existing quantization machinery.

### Mixed-precision weight allocation

Calibration alone does not address every source of recurrent error. In Dory2, small matrices such as loop-conditioning projections, the state-update projection, and the Gated DeltaProduct alpha/beta projections influence how information is carried from one step to the next. I kept the selected two-dimensional tensors of these types in FP16 while quantizing the remaining weights with Q4_K_M.

The calibrated Q4 variants were tested alongside ordinary quantization on 128 validation questions. The calibration run used 16 chunks at a context size of 512 for each loop budget; observation-count checks verified that shared projections were sampled across all intended loops. The protected mixed-precision candidate was selected using validation results, before the held-out comparison.

| Quantization configuration | Size (GB) | Validation BERTScore F1 |
|---|---:|---:|
| BF16 | 8.24 | 0.90561 |
| Q4_K_M, no importance matrix | 2.65 | 0.90592 |
| Q4_K_M, single-budget calibration | 2.65 | 0.90666 |
| Q4_K_M, trajectory calibration | 2.65 | 0.90739 |
| **Q4-Mixed, trajectory calibration + protected tensors** | **2.93** | **0.90766** |
| Q5-Mixed, trajectory calibration + protected tensors | 3.26 | 0.90578 |

The released Q4-Mixed checkpoint averages 5.68 bits per weight, including the higher-precision tensors and quantization metadata. No additional fine-tuning was performed after compression.

## Evaluation

I evaluated the two checkpoints and the published [Qwen2.5-7B financial adapter](https://huggingface.co/xczou/qwen2.5-7b-financial-lora) on the same 256 held-out Investopedia questions, using greedy decoding with a maximum of 300 new tokens. Responses were compared against their references using RoBERTa-large BERTScore F1.

| Model | Checkpoint size (GB) | BERTScore F1 |
|---|---:|---:|
| Qwen2.5-7B Financial (published adapter) | 15.23 (BF16 base) | 0.90484 |
| Dory2.0-4B Financial BF16 | 8.24 | 0.90197 |
| **Dory2.0-4B Financial Q4-Mixed** | **2.93** | **0.90216** |

The Qwen size is the sum of its four original [BF16 weight files](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/main), 15,231,299,640 bytes, excluding the separate adapter. The published adapter was evaluated with the base model loaded in NF4, so this size is not its quantized runtime footprint.

The 4B model produces responses with a BERTScore close to the 7B reference, and the quantized checkpoint retains essentially the same score as its BF16 counterpart. BERTScore measures semantic similarity rather than verified factual accuracy; the results do not establish equivalence to the 7B model. Paired confidence intervals and numerical-token metrics are in the [benchmark documentation](https://github.com/pchintar/FinEdge/tree/cpu-trajectory-quantization#results).

### GPU inference

For both GGUF checkpoints I used an NVIDIA L40S, two recurrence loops, a 4096-token context, and batch/ubatch size 512.

| Model | Decode (tokens/s) | Prefill (tokens/s) | Mean latency |
|---|---:|---:|---:|
| BF16 | 58.30 | 807.67 | 656 ms |
| **Q4-Mixed** | **115.99** | **1168.19** | **328 ms** |

Quantization reduces the checkpoint to roughly one-third of its original size and nearly doubles GPU decoding throughput.

### CPU inference

I also evaluated the checkpoints on an Intel Xeon Gold 6326 using eight threads and 32 validation questions. The context length and loop count were unchanged; the cross-request prompt cache was disabled, and Q4 weight repacking was disabled to reduce peak host memory.

| Model | Peak host RAM (GB) | Decode (tokens/s) | Mean latency |
|---|---:|---:|---:|
| BF16 | 8.84 | 5.57 | 7.13 s |
| **Q4-Mixed** | **3.54** | **11.50** | **3.80 s** |

RAM is peak server RSS, not GPU VRAM.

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
