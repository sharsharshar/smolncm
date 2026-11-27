"""How well the frozen tokenizer rebuilds the benchmark's reference answers: the ceiling no generator
can beat. Reports token accuracy overall, on numbers, on capitalized words and at the 32-token
region seams, whole-answer exact match, and ROUGE-L of the rebuilt text against the original.

    uv run python scripts/tokenizer_ceiling.py --tokenizer runs/tok-interp/tokenizer-fine-15lv/tokenizer.pt \
        --data data/generator/sft/val --n 1500 --out runs/tok-ceiling --device cuda
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.benchmark import sample_questions  # noqa: E402
from smolncm.bench import regions_needed, rouge_l  # noqa: E402
from smolncm.data.pairs import PairDataset  # noqa: E402
from smolncm.data.sources import load_text_tokenizer  # noqa: E402
from smolncm.tokenizer.checkpoint import load_tokenizer  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/generator/sft/val"))
    parser.add_argument("--n", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=0, help="same seed as scripts/benchmark.py picks the same questions")
    parser.add_argument("--levels", type=int, default=None, help="decode from the first N levels only (nested dropout)")
    parser.add_argument("--out", type=Path, default=Path("runs/tok-ceiling"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    text = load_text_tokenizer()
    tokenizer = load_tokenizer(args.tokenizer, args.device).eval()
    config = tokenizer.config
    pad, region = config.pad_id, config.region_size
    questions = sample_questions(PairDataset(args.data), args.n, pad, args.seed)
    pieces = [text.id_to_token(i) or "" for i in range(text.get_vocab_size())]
    digit = torch.tensor([any(c.isdigit() for c in p) for p in pieces], device=args.device)
    # BPE marks a leading space with "G-dot"; a capital after it is a word start, usually a name.
    capital = torch.tensor([p.lstrip("Ġ")[:1].isupper() for p in pieces], device=args.device)

    counts = {k: [0, 0] for k in ("all", "numbers", "capitalized", "seam", "interior")}
    exact = ends = 0
    scores = []
    for _, answer in questions:
        regions = min(config.max_regions, regions_needed(len(answer), region))
        row = (answer + [pad] * (regions * region))[: regions * region]
        tokens = torch.tensor([row], device=args.device)
        rebuilt = tokenizer.decode(list(tokenizer.encode(tokens))[: args.levels]).argmax(dim=-1)
        real = tokens[0, : len(answer)]
        hit = rebuilt[0, : len(answer)] == real
        position = torch.arange(len(answer), device=args.device) % region
        seam = (position == 0) | (position == region - 1)
        for name, mask in (("all", torch.ones_like(hit)), ("numbers", digit[real]), ("capitalized", capital[real]),
                           ("seam", seam), ("interior", ~seam)):
            counts[name][0] += int(hit[mask].sum())
            counts[name][1] += int(mask.sum())
        out = rebuilt[0].tolist()
        out = out[: out.index(pad)] if pad in out else out
        exact += out == answer
        ends += len(out) == len(answer)
        scores.append(rouge_l(text.decode(out), text.decode(answer)))

    report = {"n": len(questions), "token_accuracy": {k: c / max(1, t) for k, (c, t) in counts.items()},
              "tokens": {k: t for k, (_, t) in counts.items()}, "answer_exact": exact / len(questions),
              "end_correct": ends / len(questions), "rouge_l_rebuilt_vs_reference": sum(scores) / len(scores)}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "ceiling.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
