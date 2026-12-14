"""What a generator pays to predict a tokenizer's codes, in nats per text token, by level.

    python scripts/probe_nats.py --ncm runs/probe/generator.pt --tokenizer runs/tok/tokenizer.pt \
        --data data/generator/pretrain-1b/val --n 1000 --levels 12 --out runs/probe/nats

A probe generator trained on one tokenizer predicts every level of held-out text from the true
codes below it (teacher forcing, no corruption). Summing a level's cross-entropy and dividing by
the text's tokens puts tokenizers with different codes on one scale: fewer nats per token means
the codes are easier to predict from the prompt and the coarser levels.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.code_swap import reference_batch  # noqa: E402
from smolncm.generator.teacher import IGNORE, teacher_forward  # noqa: E402

GROUPS = {"levels_1_4": (0, 4), "levels_5_7": (4, 7), "levels_8_up": (7, None)}


@torch.no_grad()
def probe_row(model, tokenizer, prompt: list[int], reference: list[int], levels: int) -> dict:
    """One held-out example: summed cross-entropy and wrong picks per level."""
    device = next(model.parameters()).device
    batch = reference_batch(model.config, prompt, reference, device)
    output, inputs = teacher_forward(model, tokenizer, batch, corrupt=False)
    nll, wrong, positions = [], [], []
    for level in range(levels):
        logits, labels = output.level_logits[level].float()[0], inputs.labels[level][0]
        graded = labels != IGNORE
        nll.append(float(F.cross_entropy(logits, labels, ignore_index=IGNORE, reduction="sum")))
        wrong.append(int((logits.argmax(dim=-1)[graded] != labels[graded]).sum()))
        positions.append(int(graded.sum()))
    return {"tokens": len(reference), "nll": nll, "wrong": wrong, "positions": positions}


def summarize(rows: list[dict], resamples: int = 1000, seed: int = 0) -> dict:
    """Nats per text token by level and level group, with a bootstrap interval over examples."""
    nll = np.array([row["nll"] for row in rows])  # (examples, levels)
    tokens = np.array([row["tokens"] for row in rows], dtype=np.float64)
    picks = np.random.default_rng(seed).integers(0, len(rows), size=(resamples, len(rows)))

    def stat(columns: np.ndarray) -> dict:
        per_example = columns.sum(axis=1)
        draws = per_example[picks].sum(axis=1) / tokens[picks].sum(axis=1)
        low, high = np.percentile(draws, [2.5, 97.5])
        return {"nats_per_token": float(per_example.sum() / tokens.sum()), "low": float(low), "high": float(high)}

    wrong = np.array([row["wrong"] for row in rows]).sum(axis=0)
    positions = np.array([row["positions"] for row in rows]).sum(axis=0)
    out = {"examples": len(rows), "tokens": int(tokens.sum()), "all": stat(nll),
           "by_level": [stat(nll[:, k : k + 1]) for k in range(nll.shape[1])],
           "code_error": (wrong / np.maximum(positions, 1)).tolist()}
    for name, (first, last) in GROUPS.items():
        out[name] = stat(nll[:, first:last])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ncm", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/generator/pretrain-1b/val"))
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--levels", type=int, default=12, help="score the first N levels")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    from scripts.benchmark import sample_questions
    from smolncm.data.pairs import PairDataset
    from smolncm.generator.train import load_generator
    from smolncm.tokenizer.checkpoint import load_tokenizer

    tokenizer = load_tokenizer(args.tokenizer, args.device).eval()
    model = load_generator(args.ncm, args.device).eval()
    examples = sample_questions(PairDataset(args.data), args.n, model.config.pad_id, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with (args.out / "rows.jsonl").open("w") as handle:
        for prompt, reference in examples:
            if not reference:
                continue
            rows.append(probe_row(model, tokenizer, prompt, reference, args.levels))
            handle.write(json.dumps(rows[-1]) + "\n")
    summary = summarize(rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "by_level"}, indent=1))


if __name__ == "__main__":
    main()
