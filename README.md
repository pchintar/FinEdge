# FinEdge

Single-GPU financial question answering with Qwen3.5-9B, data-efficient supervised fine-tuning and a reproducible comparison against the published Qwen2.5-7B financial adapter.

| Component | Published baseline | Proposed experiment |
| --- | --- | --- |
| Base | Qwen2.5-7B-Instruct | Qwen3.5-9B |
| Adaptation | 4-bit QLoRA, rank 16 | BF16 LoRA, EVA initialization, rank 16 average |
| Training data | Full Investopedia train split (~206K) | 50K T-SHIRT-selected examples |
| Evaluation | Published adapter | Both adapters, same test examples and decoding |

The 9B model is **not smaller than 7B**. The hypothesis is that better initialization and fewer examples reduce total GPU time while improving quality. Neither improvement has been established yet. Published reference numbers: BERTScore F1 0.8986, perplexity 3.33, approximately 24 hours on a T4 (see the model card). Our benchmark reruns the published adapter rather than assuming those numbers transfer unchanged.

## Boston University SCC

Use a single BF16-capable GPU; an 80GB A100 is recommended for the first run. GPU memory and runtime depend on sequence length, kernels and software. The scripts use ordinary Transformers/PEFT and SDPA, not custom fused training kernels.

```bash
# Mac terminal
ssh pchintar@scc1.bu.edu

# SCC login node (keep code and results in persistent home/project storage)
git clone https://github.com/pchintar/FinEdge.git
cd FinEdge
qrsh -now n -l gpus=1 -l gpu_memory=80G -pe omp 8 -l h_rt=04:00:00

# Assigned compute node, outside Singularity
cd ~/FinEdge
hostname
nvidia-smi
echo "$CUDA_VISIBLE_DEVICES"
df -h /scratch
module load miniconda
module load academic-ml/fall-2026
conda activate fall-2026-pyt
export OMP_NUM_THREADS=8
bash setup_scc.sh
set -o pipefail
bash run_scc.sh pilot 2>&1 | tee -a pilot.log
```

The pilot downloads the data and model, scores 2,048 examples with GPT-2, selects 512, calibrates EVA on 128, runs 20 optimizer steps and evaluates 100 held-out validation questions. It checks compatibility and produces timing/VRAM measurements; it is **not** a final result.

After the pilot succeeds, leave the interactive compute node with `exit`, return to the repository on the SCC login node, and submit the complete run with a suitable time limit/GPU allocation:

```bash
cd ~/FinEdge
qsub -N finedge_full job_scc.sh full
qstat -u "$USER"
```

The scheduler can assign a different compute node for the full run. The default Hugging Face cache under /scratch/$USER is node-local and temporary; reuse a cache when available, or set HF_HOME to your approved persistent project storage before both jobs (for batch submission, pass it with qsub -v HF_HOME). Keep checkpoints and metrics on persistent storage and verify free space before downloading. Do not copy the SURROUND environments or enter Singularity for FinEdge.

The default job limit is 12 hours, not a guaranteed completion estimate. Inspect the pilot timing and SCC queue policies first. For longer jobs, override the permitted walltime. Selection and checkpoints are retained separately. If allocation memory is insufficient, use the explicit training commands below with `--batch 1 --grad-accum 16`. Avoid 4-bit Qwen3.5 for this experiment. Optional architecture-specific linear-attention kernels may accelerate training if supported by the SCC CUDA/PyTorch stack; they are not required by the setup script.

## Individual stages

```bash
source "${FINEDGE_VENV:-$HOME/.venvs/finedge}/bin/activate"
export HF_HOME=/scratch/$USER/finedge-cache
python -u prepare.py
python -u select_data.py --budget 50000
python -u train.py --out runs/full_eva --gradient-checkpointing
python -u evaluate.py --adapter runs/full_eva/adapter --out runs/full_eval
```

To resume from a checkpoint, repeat the identical training command with `--resume runs/full_eva/checkpoint-250` (substitute the actual existing checkpoint). The full run uses the official test split only for final evaluation. For development, use validation with `--no-baseline --data data/validation.jsonl`. Never select a configuration using the test results.

### Controlled experiments

```bash
bash run_scc.sh controls
```

This runs random-selection vanilla LoRA, T-SHIRT vanilla LoRA, and compares them with EVA+T-SHIRT and the unfine-tuned Qwen3.5 on validation. All use the same nominal selection budget; exact token counts and skipped overlength rows are logged. Random and selected samples come from the same pool.

For a same-GPU training-cost comparison, an optional Qwen2.5 QLoRA run on the prepared full training set is available:

```bash
python -u train.py --model Qwen/Qwen2.5-7B-Instruct --data data/train.jsonl --init vanilla --quant --batch 1 --grad-accum 8 --lr 2e-4 --gradient-checkpointing --out runs/qlora_control
```

This is a controlled reproduction, not an assertion that every hyperparameter matches the original. For a causal claim about training efficiency, include selection and EVA calibration time, compare actual GPU allocation, and report the full-data QLoRA control.

## Method

- **Data preparation:** pinned dataset revision, exact normalized QA deduplication in training, exclusion of exact official-test questions from training, article-group validation split, and removal of exact validation-question overlaps. Original test article overlaps are logged; this is not a completely article-disjoint official benchmark.
- **T-SHIRT-style selection:** GPT-2 estimates response-token loss with/without the question under shared embedding perturbations. High absolute token differences are kept globally per draw; high mean S-IFD samples are shortlisted, then low variance samples selected. Defaults: five draws, top 50% tokens, shortlist multiplier 2, perturbation scale 5. This is a reimplementation with explicit handling for missing/invalid scores and truncated scorer sequences, not the authors' exact code. No test scoring is involved.
- **EVA LoRA:** activation-based SVD initialization and rank redistribution (`rho=2`); BF16 base weights remain frozen. Answer-only loss, dynamic padding, no unsafe concatenation across recurrent/linear-attention sequence boundaries, cosine schedule, gradient accumulation.
- **Evaluation:** greedy non-thinking decoding, reference-answer BERTScore F1, answer-token NLL/perplexity, bits per UTF-8 byte, per-example paired bootstrap CI. Perplexity is tokenizer-dependent and BERTScore is semantic similarity, not a guarantee of factual correctness. Add independent financial factuality assessment before making quality claims.

## Outputs

| File | Contents |
| --- | --- |
| `data/manifest.json` | Dataset revision, split counts, overlap audit |
| `data/selected/selection.json` | Selection budget, walltime and GPU memory |
| `runs/full_eva/metrics.json` | Initialization and optimization time, GPU peak, tokens, trainable parameters |
| `runs/full_eval/results.json` | Metrics for both models and paired CI |
| `runs/full_eval/*.jsonl` | Per-question predictions, reference and scores |
| `runs/environment.txt` | Installed dependency versions |

Compare end-to-end selection + training time against the same-GPU QLoRA run, not just optimizer throughput.

## References and data

- [Published financial adapter](https://huggingface.co/xczou/qwen2.5-7b-financial-lora)
- [Investopedia dataset](https://huggingface.co/datasets/FinLang/investopedia-instruction-tuning-dataset) (CC BY-NC 4.0; comply with dataset license)
- [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)
- [EVA](https://arxiv.org/abs/2410.07170), [PEFT LoRA documentation](https://huggingface.co/docs/peft/main/package_reference/lora)
- [T-SHIRT](https://arxiv.org/abs/2506.01317), [reference implementation](https://github.com/Dynamite321/T-SHIRT)

No datasets, model weights or credentials are committed. CPU tests: `python -m unittest -v test_cpu.py`. GPU execution and benchmark results are pending.

## Dory 2.0 (4B) full-data experiment

FinEdge is not tied to Qwen. The Dory experiment uses NVIDIA's native NeMo
AutoModel implementation, BF16 rank-16 LoRA, two recurrent loops (NVIDIA's
recommended starting point), one epoch on the entire cleaned training split,
and the existing group-held-out validation set. The 2,048-token length limit
is reported via retained-row counts; no test examples are used for training or
checkpoint selection. The job verifies actual CUDA forward/backward and cached
generation before optimizing; it does not reuse Qwen adapters or EVA hooks.

From an SCC login node:

```bash
cd ~/FinEdge
git pull --ff-only
ROOT="/net/scc-212/scratch/$USER/finedge/dory-runs"
mkdir -p "$ROOT/logs"
qsub -q a100 -o "$ROOT/logs/" -v FINEDGE_DORY_BATCH=16,FINEDGE_DORY_CHECKPOINT_GROUP=0,FINEDGE_DORY_ANSWER_ONLY=1 job_dory_scc.sh
qstat -u "$USER"
```

The scheduler owns the job; disconnecting SSH does not stop it. The job
requests one 80 GB GPU for up to 24 hours, uses a separate node-local virtual
environment, and restores the latest complete optimizer checkpoint on
resubmission. Output, checkpoints and logs are in `/net/scc-212/scratch/$USER/finedge/dory-runs/` (node-local scratch mounted across SCC). Validation is saved to `dory_val128/` and the previous test sample, if available, to `dory_test256_fresh/`. Back up the final adapter externally; scratch is not permanent. The optimized configuration was benchmarked on an A100 at 0.538 seconds per optimizer step versus 4.395 seconds for the original configuration, with all examples preserved and BF16 gradient relative L2 difference 3.59%. The job logs the NeMo source revision and installed
versions. If the original cleaned scratch dataset is unavailable, it reconstructs
the pinned split and verifies the expected counts. Dory requires the native
backend when loading its adapter for inference.

- [Dory2 BF16 model](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16)
- [NeMo AutoModel Dory2 support](https://docs.nvidia.com/nemo/automodel/model-coverage/large-language-models/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16)

No Dory GPU runtime or score is claimed until the SCC experiment completes.
