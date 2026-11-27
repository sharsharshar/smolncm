"""Measure how far level 0's canvas size lands from the answer's true region count, and write the
SFT canvas mix that matches it (blended with the old mix) for train_generator.py --canvas-offsets.

Held-out answers only, and never the benchmark's: the rows scripts/benchmark.py would pick
(--n and --seed as there) are left out, so the mix is not fitted to the questions it is scored on.

    uv run python scripts/level0_offsets.py --ncm runs/gen-sft-big/sft/generator.pt \
        --data data/generator/sft/val --n 4000 --out runs/level0-offsets/offsets.json --device cpu
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smolncm.bench import regions_needed  # noqa: E402
from smolncm.data.pairs import PairDataset  # noqa: E402
from smolncm.generator.batching import CanvasMix, blend_offsets  # noqa: E402
from smolncm.generator.generate import percentile_regions  # noqa: E402
from smolncm.generator.train import load_generator  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ncm", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/generator/sft/val"))
    parser.add_argument("--n", type=int, default=4000, help="held-out answers to measure on")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--benchmark-n", type=int, default=1500, help="the benchmark's --n, whose rows are left out")
    parser.add_argument("--benchmark-seed", type=int, default=0)
    parser.add_argument("--percentile", type=float, default=0.7, help="as generation uses it")
    parser.add_argument("--weight", type=float, default=0.5, help="share of the measurement; the rest is the old mix")
    parser.add_argument("--lowest", type=int, default=-4)
    parser.add_argument("--highest", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model = load_generator(args.ncm, args.device).eval()
    pad_id = model.config.pad_id
    data = PairDataset(args.data)
    rows = [(g, r) for g in data.groups for r in range(len(g.canvas))]
    # The same draw as scripts/benchmark.py's sample_questions, so those rows can be skipped.
    benchmark = set(np.random.default_rng(args.benchmark_seed).choice(
        len(rows), size=min(args.benchmark_n, len(rows)), replace=False).tolist())
    rest = [i for i in range(len(rows)) if i not in benchmark]
    picks = np.random.default_rng(args.seed).choice(len(rest), size=min(args.n, len(rest)), replace=False)

    counts: dict[int, int] = {}
    with torch.no_grad():
        for j in picks:
            group, row = rows[rest[j]]
            prompt = torch.tensor([group.prompts[group.offsets[row]: group.offsets[row + 1]].tolist()], device=args.device)
            answer = group.canvas[row].tolist()
            tokens = answer.index(pad_id) if pad_id in answer else len(answer)
            out = model(prompt, torch.tensor([prompt.shape[1]], device=args.device), [], with_level0=True)
            asked = percentile_regions(out.level0_logits.float().softmax(dim=-1)[0], args.percentile)
            offset = asked - regions_needed(tokens, model.config.region_size)
            counts[offset] = counts.get(offset, 0) + 1

    total = sum(counts.values())
    offsets = blend_offsets(counts, CanvasMix(), args.weight, args.lowest, args.highest)
    result = {
        "ncm": str(args.ncm), "n": total, "percentile": args.percentile, "weight": args.weight,
        "counts": {str(k): v for k, v in sorted(counts.items())},
        "measured": {str(k): v / total for k, v in sorted(counts.items())},
        "offsets": {str(k): p for k, p in offsets},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    early = sum(v for k, v in counts.items() if k < 0) / total
    late = sum(v for k, v in counts.items() if k > 0) / total
    print(f"{total} answers: too small {early:.1%}, exact {counts.get(0, 0) / total:.1%}, too big {late:.1%}")
    print("blended:", " ".join(f"{k:+d}:{p:.3f}" for k, p in offsets))


if __name__ == "__main__":
    main()
