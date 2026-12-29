---
language:
- en
license: other
license_name: openmdw-1.1-noncommercial-research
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

I wanted to see how far the fine-tuned Dory2 model could be compressed without sacrificing its ability to answer financial questions. Since Dory2 repeatedly applies the same set of layers, quantizing it is a little different from quantizing a conventional transformer: an error introduced in one loop can affect the next.

This is the mixed-precision GGUF version of my [financial fine-tuned Dory2-4B](https://huggingface.co/pchintar0512/Dory2.0-4B-Financial-BF16-GGUF). It occupies **2.93 GB** and was evaluated on both GPU and CPU.

## Fine-tuning

The model was trained using supervised LoRA on the [FinLang Investopedia dataset](https://huggingface.co/datasets/FinLang/investopedia-instruction-tuning-dataset). The training data contains questions and answers on topics ranging from personal finance to investing and business. After cleaning and splitting, 169,959 training examples remained before sequence-length filtering.

| Training setting | Value |
|---|---|
| Base model | NVIDIA Nemotron Labs Dory2.0-4B |
| Method | Answer-only BF16 LoRA |
| LoRA rank / alpha | 16 / 32 |
| Epochs | 1 |
| Recurrence loops | 2 |
| Maximum sequence length | 2048 |

To prevent exact question overlap, test questions were excluded from training and validation was split by article group. The official test split may still share source articles with training. I used NeMo AutoModel to train the adapter, then merged it with the base weights and exported the result to GGUF.

## Quantization

My approach was to calibrate the model across several reasoning budgets (1–4 loops), rather than relying on a single budget. The activation statistics from these runs are combined into one importance matrix. I then quantized the shared weights using Q4_K_M while keeping selected loop-conditioning and recurrent-update tensors at higher precision.

The idea was inspired by Nux Li's [work on quantizing looped transformers](https://arxiv.org/abs/2609.30820). Unlike the paper's GPTQ approach, this implementation uses diagonal activation second moments through llama.cpp's importance matrix. The final checkpoint averages 5.68 bits per weight, including higher-precision tensors. A separate validation split was used to choose this configuration; no additional training was needed.

## Evaluation

I compared both checkpoints with the published [Qwen2.5-7B financial adapter](https://huggingface.co/xczou/qwen2.5-7b-financial-lora) on the same 256 held-out Investopedia questions. All models used greedy decoding, a 300-token generation limit and the same unrescaled RoBERTa-large BERTScore evaluation.

| Model | Checkpoint size (GB) | BERTScore F1 |
|---|---:|---:|
| Qwen2.5-7B Financial (published adapter) | 15.23 (BF16 base) | 0.90484 |
| Dory2.0-4B Financial BF16 | 8.24 | 0.90197 |
| **Dory2.0-4B Financial Q4-Mixed** | **2.93** | **0.90216** |

*The Qwen size is 15,231,299,640 bytes, summed over the four original [BF16 weight shards](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/main), excluding its separate LoRA adapter. For the quality comparison, the original base was loaded in NF4. It is therefore not a measurement of Qwen's quantized file size or runtime memory.*

The smaller model comes close to the 7B baseline on semantic similarity, and quantization leaves its BERTScore essentially unchanged. I would not interpret this as evidence that the 4B model is equivalent to the 7B model across financial tasks.

### GPU performance

The two Dory2 checkpoints were benchmarked on a single NVIDIA L40S, with two loops, a 4096-token context and batch/ubatch size 512.

| Model | Decode (tokens/s) | Prefill (tokens/s) | Mean latency |
|---|---:|---:|---:|
| BF16 | 58.30 | 807.67 | 656 ms |
| **Q4-Mixed** | **115.99** | **1168.19** | **328 ms** |

The main benefit of quantization is that the model occupies about a third of the original BF16 storage and generates tokens nearly twice as fast, with similar scores on the held-out questions.

### CPU performance

A separate run used 32 validation questions on an Intel Xeon Gold 6326 (8 threads), with two loops, a 4096-token context and the cross-request prompt cache disabled. Weight repacking was disabled for Q4-Mixed to reduce memory usage.

| Model | Peak host RAM (GB) | Decode (tokens/s) | Mean latency |
|---|---:|---:|---:|
| BF16 | 8.84 | 5.57 | 7.13 s |
| **Q4-Mixed** | **3.54** | **11.50** | **3.80 s** |

The CPU measurements report peak server RSS, not GPU VRAM. Detailed statistical results are available in the [benchmark documentation](https://github.com/pchintar/FinEdge/tree/cpu-trajectory-quantization#results).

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

The evaluation focuses on financial question answering, rather than broader financial reasoning or numerical accuracy. BERTScore compares semantic similarity to reference answers; it does not verify factual correctness. Long-context performance was not evaluated, and the model should not be relied upon for consequential financial decisions.

The original NVIDIA model is licensed under OpenMDW-1.1 and the training dataset under CC BY-NC 4.0. This release is intended for non-commercial research and education; no commercial-use clearance is asserted. See [LICENSE.md](LICENSE.md) for details.

## References

- F. Ladhak et al. (2026). [One Model to Loop Them All: Elastic Latent Recurrence for Language Models](https://arxiv.org/abs/2610.12582).
- N. Li (2026). [Quantizing Looped Transformers: Feedback Exposure and Calibration Blindness](https://arxiv.org/abs/2609.30820).
- [NVIDIA Dory2.0-4B base model](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16).
- [FinLang Investopedia instruction-tuning dataset](https://huggingface.co/datasets/FinLang/investopedia-instruction-tuning-dataset).
- [Training, quantization and benchmark code](https://github.com/pchintar/FinEdge/tree/cpu-trajectory-quantization).
