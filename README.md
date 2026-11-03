# ncm-llm

A small question-answering model built on Next-Concept Modeling, with answer length
that adapts to the question. See `DESIGN.md` for the idea and the decisions so far.

## Local setup

```bash
uv sync
uv run pytest
```

## Running the whole session on a National Compute node

`scripts/runbook.py` runs everything on one 8-GPU node: data prep, a short autotune, the
tokenizer, NCM and AR pretraining (4 GPUs each), both SFTs, and small ablations on any GPU
that would otherwise idle. It works to a clock: pretraining step counts come from the
measured speed, every job has a hard deadline, and every run checkpoints and resumes.

1. Make a fine-grained GitHub token with read-only access to this repo, expiring in a few days.
2. Request the node from Marshall and, as soon as it's yours, on the node:
   ```bash
   export GITHUB_TOKEN=<token>
   curl -fsSL -H "Authorization: Bearer $GITHUB_TOKEN" \
     https://raw.githubusercontent.com/sharsharshar/ncm-llm/main/scripts/node/start.sh -o start.sh
   BUDGET_MINUTES=165 sh start.sh
   ```
   `BUDGET_MINUTES` counts from now. At $32/hour, 165 minutes is about $88; keep ~10 minutes
   of credits back for copying and release (the node is taken back the moment credits hit $0).
3. In your workspace, start copying results off as they appear:
   `sh pull_results.sh <ssh_user>@<node_ip>` (from `scripts/node/`).
4. Watch: `tail -F ~/ncm/runs/runbook/runbook.log` or `cat ~/ncm/runs/runbook/status.json`.
5. When the log says `runbook done`, check the last copy finished, then **release the node**.
   It keeps billing until you do.

To stop early, touch `~/ncm/runs/<run>/STOP` (that run checkpoints, evaluates and exits) or
`docker rm -f ncm` (everything stops at once; runs resume from their last checkpoint).
Rehearse locally first, on CPU:
`uv run python scripts/runbook.py --profile rehearsal --device cpu --gpus 4 --budget-minutes 30`.

## Train the tokenizer on a GPU (Colab, H100)

PyTorch is already installed on Colab and most GPU images, so only the light
dependencies are needed:

```bash
git clone <this repo> ncm-llm && cd ncm-llm
pip install huggingface_hub numpy pyarrow tokenizers

# Stream ~300M positions from smollm-corpus and smol-smoltalk into data/tokenizer (~600 MB)
python scripts/prepare_tokenizer_data.py --train-tokens 300000000 --val-tokens 2000000

# Train; writes checkpoints/tokenizer/tokenizer.pt and log.jsonl
python scripts/train_tokenizer.py --tokens-per-batch 65536
```

`--tokens-per-batch 65536` is sized for an 80 GB H100. On a 40 GB A100 or a 24 GB L4,
use 32768 or 16384. Colab's T4 has no bf16 support, so it runs in fp32 and is slow.

Every eval step prints accuracy after 1 to 4 levels, whole-sequence accuracy, end-marker
accuracy, and codebook coverage and effective usage per level.

## Train the generator

Needs a trained tokenizer at `checkpoints/tokenizer/tokenizer.pt`.

```bash
# Pretraining pairs: documents cut at sentence breaks into (prompt, canvas); ~20 GB for 10B positions
python scripts/prepare_generator_data.py --stage pretrain --train-tokens 10000000000 --workers 16
# SFT pairs: first question and answer of every smol-smoltalk conversation
python scripts/prepare_generator_data.py --stage sft

python scripts/train_generator.py --stage pretrain
python scripts/train_generator.py --stage sft --init-from checkpoints/generator-pretrain/generator.pt
```

## Train the AR baseline

SmolLM2-135M's architecture with random weights, on exactly the documents the generator's
pretraining data used (run the generator's `--stage pretrain` prep first).

```bash
python scripts/prepare_ar_data.py --workers 16
python scripts/train_ar.py --stage pretrain
python scripts/train_ar.py --stage sft --init-from checkpoints/ar-pretrain/model
```

## Generator evaluation

Each eval step prints per-level loss and accuracy, level-0 accuracy (exact and within one
region), BLANK and MORE accuracy, and `prompt_dependence`: how much harder the answers get
when the question is removed (0 means the model ignores the question).

## Figures

`figures/` holds the plots from the first B300 run (2026-11-02), styled after the NCM paper, as PDF and PNG,
plus `numbers.json` with every plotted value, since `runs/` is not in git. Regenerate them from a
local `runs/` with:

```
uv run --group figures python scripts/make_figures.py
```

- `tokenizer_schedules`: full-depth and per-level reconstruction accuracy for 7 level schedules (3 seeds for 3 of them)
- `tokenizer_ablations`: nested dropout and decoder depth, 3 seeds each
- `tokenizer_lr_sweep`: the 5-run learning-rate sweep that picked the tokenizer
- `generator_ablations`: small-generator variants against the baseline, one seed
- `canvas_mix`: BLANK, MORE and length accuracy for 3 SFT canvas mixes
- `training_curves`: NCM pretraining loss by level and AR pretraining loss
