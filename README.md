# FinEdge

A financial question-answering model based on NVIDIA Nemotron Labs Dory2.0-4B, fine-tuned on FinLang Investopedia and compressed using recurrence-aware mixed-precision GGUF quantization. The project focuses on reproducible model training, compression and GPU/CPU inference benchmarks.

## Method

- BF16 LoRA (rank 16, alpha 32), two reasoning loops, one epoch on the cleaned financial training split (169,959 examples before length filtering).
- Merge the trained adapter into the original BF16 weights before GGUF export.
- Calibrate shared weight projections over reasoning budgets of 1–4 loops and combine activation second moments; preserve sensitive loop-control and recurrent-update tensors in higher precision.
- Compare ordinary Q4_K_M, single-budget calibration, joint trajectory calibration and protected mixed precision on validation. The selected Q4-Protected model uses 5.68 effective bits per weight including higher-precision tensors.

This adapts the trajectory calibration principle of [Quantizing Looped Transformers](https://arxiv.org/abs/2609.30820) to llama.cpp importance-matrix quantization; it is not full Hessian GPTQ.

## Results

### GPU — NVIDIA L40S, 256 held-out questions

| Model | BERTScore F1 | Size (GB) | Decode (tok/s) | Prefill (tok/s) | Mean latency |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-7B financial adapter (NF4) | 0.904841 | 15.23 (BF16 base) | — | — | — |
| Dory2-4B Financial BF16 | 0.901973 | 8.24 | 58.30 | 807.67 | 656 ms |
| Dory2-4B Financial Q4-Mixed | 0.902157 | 2.93 | 115.99 | 1168.19 | 328 ms |

The Q4-Mixed model is 64.5% smaller than the merged BF16 GGUF, decodes 1.99× faster, and has 49.96% lower mean request latency on the L40S. Its paired BERTScore difference versus BF16 is +0.000184 (95% bootstrap CI [−0.001677, +0.002053]); this supports retention within a 0.005 margin, not a statistically significant improvement. Against the 7B financial adapter, the difference is −0.002685 (95% CI [−0.006432, +0.000810]); strict non-inferiority at a 0.005 margin is not established.

All three models used the identical held-out IDs and references, greedy generation with a 300-token limit, and unrescaled RoBERTa-large BERTScore. The GGUF models ran with two loops, a 4096-token context and batch/ubatch 512; the published adapter used the native Transformers NF4 backend. The GPU throughput comparison is between our two GGUF checkpoints only. The Qwen size is 15,231,299,640 bytes, summed over the four original [BF16 weight shards](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/main), excluding its separate LoRA adapter. For the quality comparison, the original base was loaded in NF4. It is therefore not a measurement of Qwen's quantized file size or runtime memory.

Numeric-token precision/recall were 0.2435/0.2386 (BF16) and 0.2688/0.2538 (Q4-Mixed).

### GPU — NVIDIA A40, 128 validation questions, two loops

| Model | File size (GB) | BERTScore F1 | Decode (tokens/s) | Mean latency (s) |
| --- | ---: | ---: | ---: | ---: |
| Fine-tuned BF16 GGUF | 8.24 | 0.905606 | 45.73 | 0.897 |
| Q4 plain | 2.65 | 0.905918 | 90.92 | 0.473 |
| Q4 single-budget | 2.65 | 0.906663 | 90.99 | 0.470 |
| Q4 trajectory | 2.65 | 0.907388 | 90.95 | 0.473 |
| **Q4-Protected** | **2.93** | **0.907664** | **88.16** | **0.488** |
| Q5-Protected | 3.26 | 0.905785 | 82.23 | 0.516 |

On this validation run, the selected model had 1.93x GPU decoding throughput. These are validation results, not evidence of a statistically significant quality improvement. Numeric-token recall was 0.3740 for BF16 and 0.3577 for Q4-Protected.

### CPU — Intel Xeon Gold 6326, 8 threads, 32 validation questions

| Model | Peak server RSS (GB) | Decode (tokens/s) | Mean latency (s) |
| --- | ---: | ---: | ---: |
| BF16 GGUF | 8.84 | 5.57 | 7.13 |
| Q4-Protected | 3.54 | 11.50 | 3.80 |

CPU-only, 4096-token context, prompt cache disabled; Q4 weight repacking disabled to minimize host RAM. RSS is host-process memory, not GPU VRAM.


## Reproduction

- `prepare.py`: pinned data preparation, deduplication and article-group validation split.
- `job_dory_scc.sh`, `train.py`, `dory_backend.py`: native Dory2 LoRA training on BU SCC.
- `evaluate.py`: native inference and published Qwen2.5-7B adapter comparison.
- [GGUF export, calibration, evaluation and inference](deployment/README.md).

The original Qwen experiment utilities are retained for reproducibility; no additional training is planned.

## Models and data

- [NVIDIA Dory2.0-4B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16)
- [FinLang Investopedia](https://huggingface.co/datasets/FinLang/investopedia-instruction-tuning-dataset)
- [Published Qwen2.5-7B financial adapter](https://huggingface.co/xczou/qwen2.5-7b-financial-lora)

The dataset is licensed CC BY-NC 4.0. Model distribution must comply with the base-model and applicable data licenses. No model weights, datasets or credentials are committed here. The combined Hugging Face model card and upload tooling are in [`release/`](release/).
