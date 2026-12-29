---
language:
- en
license: other
license_name: OpenMDW-1.1 base model; non-commercial research release
license_link: LICENSE.md
base_model: pchintar0512/Dory2.0-4B-Financial-BF16-GGUF
base_model_relation: quantized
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

# Dory2.0-4B-Financial-Q4-Mixed-GGUF

A mixed-precision GGUF quantization of the financial fine-tuned Dory2.0-4B BF16 checkpoint. It uses recurrence-aware activation calibration and selective higher-precision tensors, retaining 5.68 effective bits per weight.

| Property | Value |
|---|---|
| Base architecture | Dory2.0-4B, hybrid gated delta product and attention |
| Parameters | ~4B |
| File | `Dory2.0-4B-Financial-Q4-Mixed-GGUF.gguf` |
| Size | 2.93 GB (2,930,746,080 bytes) |
| Evaluated loops | 2 |
| Evaluated context | 4096 tokens |
| Intended use | Non-commercial research and education |

## Fine-tuning

The model was adapted with answer-only supervised LoRA (rank 16, alpha 32, BF16, one epoch, two recurrence loops, maximum training sequence length 2048) using NVIDIA NeMo AutoModel. The cleaned FinLang Investopedia training split contained 169,959 examples before length filtering. Training used exact-question overlap exclusion and article-group validation; official test articles are not guaranteed article-disjoint. The adapter was merged into the original BF16 checkpoint and exported to GGUF.

## Quantization

The merged BF16 model was calibrated on training-only text with inference budgets of 1, 2, 3 and 4 loops, accumulating raw activation second moments across observations of shared weights. Quantization uses Q4_K_M as the base scheme, with selected loop-conditioning and recurrent state-update tensors retained at higher precision. This is an importance-matrix adaptation of the trajectory-calibration idea in Li (2026), not Hessian GPTQ. No further training was used. Candidate selection used validation only.

## Evaluation

256 held-out questions from the prepared FinLang test split, matching all sample IDs and reference answers across models. BERTScore F1 uses RoBERTa-large (unrescaled). Greedy decoding, maximum 300 new tokens. GGUF benchmarks run on a single NVIDIA L40S using two loops, 4096 context, batch/ubatch 512. The Qwen2.5-7B baseline is the published [financial adapter](https://huggingface.co/xczou/qwen2.5-7b-financial-lora), evaluated through Transformers with NF4; its speed was not compared here.

| Model | BERTScore F1 | Size (GB) | Decode (tok/s) | Prefill (tok/s) | Mean latency |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-7B financial adapter (NF4) | 0.904841 | — | — | — | — |
| Dory2-4B Financial BF16 | 0.901973 | 8.24 | 58.30 | 807.67 | 656 ms |
| Dory2-4B Financial Q4-Mixed | 0.902157 | 2.93 | 115.99 | 1168.19 | 328 ms |

The Q4-Mixed model is 64.5% smaller than the merged BF16 GGUF, decodes 1.99× faster, and has 49.96% lower mean request latency on the L40S. Its paired BERTScore difference versus BF16 is +0.000184 (95% bootstrap CI [−0.001677, +0.002053]); this supports retention within a 0.005 margin, not a statistically significant improvement. Against the 7B financial adapter, the difference is −0.002685 (95% CI [−0.006432, +0.000810]); strict non-inferiority at a 0.005 margin is not established.

Numeric-token precision/recall: 0.2435/0.2386 (BF16) and 0.2688/0.2538 (Q4-Mixed). These are overlap metrics, not factual accuracy.

### CPU inference (secondary)

32 validation questions on Intel Xeon Gold 6326, 8 threads, 4096 context, two loops, no GPU and cross-request prompt cache disabled. Q4 repacking was disabled.

| Model | Peak server host RSS (GB) | Decode (tok/s) | Mean latency |
|---|---:|---:|---:|
| BF16 | 8.84 | 5.57 | 7.13 s |
| Q4-Mixed | 3.54 | 11.50 | 3.80 s |

Host RSS is not GPU VRAM. GPU and CPU runs used different hardware and sample counts.

## Usage

Use the [Dory-compatible llama.cpp fork](https://github.com/shan18/llama.cpp/tree/c7a2009584dce855eb7dece379010e89f1ceb521) at revision `c7a2009584dce855eb7dece379010e89f1ceb521`. Follow the [upstream runtime build instructions](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF) for your hardware.

```bash
hf download pchintar0512/Dory2.0-4B-Financial-Q4-Mixed-GGUF Dory2.0-4B-Financial-Q4-Mixed-GGUF.gguf --local-dir .
./build/bin/llama-server -m Dory2.0-4B-Financial-Q4-Mixed-GGUF.gguf \
  --alias dory -ngl 999 -t 8 -c 4096 -np 1 \
  -b 512 -ub 512 --cache-ram 0 --jinja \
  --host 127.0.0.1 --port 8080 \
  --override-kv dory2.num_loops=int:2
```

Use `-ngl 0 --no-repack` on a CPU-only build instead. The benchmark used the original chat template with thinking disabled. Example request:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dory","messages":[{"role":"system","content":"You are a financial expert."},{"role":"user","content":"What is working capital?"}],"temperature":0,"max_tokens":300,"chat_template_kwargs":{"enable_thinking":false}}'
```

## Limitations and licensing

BERTScore measures semantic similarity, not financial correctness. Numerical reasoning and factual reliability remain limited. This model is not validated for personalized advice, investment decisions, or regulated financial workflows. Long-context performance was not evaluated. The OpenMDW-1.1 base license and FinLang CC BY-NC 4.0 dataset license are documented in [LICENSE.md](LICENSE.md). No commercial-use clearance is asserted.

## References

- F. Ladhak et al. (2026). [One Model to Loop Them All: Elastic Latent Recurrence for Language Models](https://arxiv.org/abs/2610.12582).
- N. Li (2026). [Quantizing Looped Transformers: Feedback Exposure and Calibration Blindness](https://arxiv.org/abs/2609.30820).
- [NVIDIA Dory2.0-4B base model](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16).
- [FinLang Investopedia instruction-tuning dataset](https://huggingface.co/datasets/FinLang/investopedia-instruction-tuning-dataset).
- [Training, quantization and benchmark code](https://github.com/pchintar/FinEdge/tree/cpu-trajectory-quantization).
