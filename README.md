# ncm-llm

A small question-answering model built on Next-Concept Modeling, with answer length
that adapts to the question. See `DESIGN.md` for the idea and the decisions so far.

## Local setup

```bash
uv sync
uv run pytest
```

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
