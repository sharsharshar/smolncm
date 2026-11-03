"""Run small-scale ablations (ncm_llm/ablations.py) and print a summary table.

    python scripts/run_ablations.py --names schedule,corruption --device cuda
    python scripts/run_ablations.py --list
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ncm_llm.ablations import ABLATIONS, NOT_YET, SCALES, Inputs, run_ablation  # noqa: E402

KEY_METRICS = ("accuracy_by_levels", "end_accuracy", "coverage", "level_loss", "level_accuracy",
               "prompt_dependence", "level0_within_1", "blank_accuracy", "more_accuracy")


def summarize(name: str, results: dict) -> str:
    lines = [f"## {name}"]
    for variant, metrics in results.items():
        shown = {k: _round(metrics[k]) for k in KEY_METRICS if metrics.get(k) is not None}
        lines.append(f"- {variant}: {json.dumps(shown)}")
    return "\n".join(lines)


def _round(value):
    return [round(v, 4) if isinstance(v, float) else v for v in value] if isinstance(value, list) else round(value, 4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--names", default="all", help="comma-separated ablation names, or 'all'")
    parser.add_argument("--scale", choices=sorted(SCALES), default="small")
    parser.add_argument("--tokenizer-data", type=Path, default=Path("data/tokenizer"))
    parser.add_argument("--tokenizer", type=Path, default=Path("runs/tokenizer/tokenizer.pt"))
    parser.add_argument("--pairs", type=Path, default=Path("data/generator/pretrain"))
    parser.add_argument("--sft", type=Path, default=Path("data/generator/sft"))
    parser.add_argument("--out", type=Path, default=Path("runs/ablations"))
    parser.add_argument("--deadline", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0, help="repeat runs for error bars; use a separate --out per seed")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.list:
        for ablation in ABLATIONS.values():
            print(f"{ablation.name:20s} [{ablation.stage}] {', '.join(v.name for v in ablation.variants)}")
        for name, why in NOT_YET.items():
            print(f"{name:20s} not yet: {why}")
        return
    names = list(ABLATIONS) if args.names == "all" else args.names.split(",")
    unknown = [n for n in names if n not in ABLATIONS]
    if unknown:
        sys.exit(f"unknown ablations: {unknown}; see --list")
    inputs = Inputs(args.tokenizer_data, args.tokenizer, args.pairs, args.sft)
    for name in names:
        results = run_ablation(ABLATIONS[name], SCALES[args.scale], inputs, args.out, args.device, args.deadline, args.seed)
        print(summarize(name, results), flush=True)


if __name__ == "__main__":
    main()
