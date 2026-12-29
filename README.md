# FinEdge

A financial question-answering model based on NVIDIA Nemotron Labs Dory2.0-4B, fine-tuned on FinLang Investopedia and compressed using recurrence-aware mixed-precision GGUF quantization. The project focuses on reproducible model training, compression and GPU/CPU inference benchmarks.

## Method

- BF16 LoRA (rank 16, alpha 32), two reasoning loops, one epoch on the cleaned financial training split (169,959 examples before length filtering).
- Merge the trained adapter into the original BF16 weights before GGUF export.
- Calibrate shared weight projections over reasoning budgets of 1–4 loops and combine activation second moments; preserve sensitive loop-control and recurrent-update tensors in higher precision.
- Compare ordinary Q4_K_M, single-budget calibration, joint trajectory calibration and protected mixed precision on validation. The selected Q4-Protected model uses 5.68 effective bits per weight including higher-precision tensors.

This adapts the trajectory calibration principle of [Quantizing Looped Transformers](https://arxiv.org/abs/2609.30820) to llama.cpp importance-matrix quantization; it is not full Hessian GPTQ.

## Results to date

### GPU — NVIDIA A40, 128 validation questions, two loops

| Model | File size (GB) | BERTScore F1 | Decode (tokens/s) | Mean latency (s) |
| --- | ---: | ---: | ---: | ---: |
| Fine-tuned BF16 GGUF | 8.24 | 0.905606 | 45.73 | 0.897 |
| Q4 plain | 2.65 | 0.905918 | 90.92 | 0.473 |
| Q4 single-budget | 2.65 | 0.906663 | 90.99 | 0.470 |
| Q4 trajectory | 2.65 | 0.907388 | 90.95 | 0.473 |
| **Q4-Protected** | **2.93** | **0.907664** | **88.16** | **0.488** |
| Q5-Protected | 3.26 | 0.905785 | 82.23 | 0.516 |

The selected model is 64.5% smaller on disk, with 1.93x GPU decoding throughput. These are validation results, not evidence of a statistically significant quality improvement. Numeric-token recall was 0.3740 for BF16 and 0.3577 for Q4-Protected.

### CPU — Intel Xeon Gold 6326, 8 threads, 32 validation questions

| Model | Peak server RSS (GB) | Decode (tokens/s) | Mean latency (s) |
| --- | ---: | ---: | ---: |
| BF16 GGUF | 8.84 | 5.57 | 7.13 |
| Q4-Protected | 3.54 | 11.50 | 3.80 |

CPU-only, 4096-token context, prompt cache disabled; Q4 weight repacking disabled to minimize host RAM. RSS is host-process memory, not GPU VRAM.

### Held-out test

The previously evaluated native fine-tuned Dory2-4B and published Qwen2.5-7B financial adapter scored 0.901124 and 0.904841 BERTScore F1, respectively, on the fresh test sample. The final Q4-Protected held-out comparison is pending. Validation scores must not be compared directly against held-out test scores. BERTScore measures semantic similarity, not verified financial factual accuracy.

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

The dataset is licensed CC BY-NC 4.0. Model distribution must comply with the base-model and applicable data licenses. No model weights, datasets or credentials are committed here.
