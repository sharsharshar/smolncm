"""Print random benchmark questions with each model's answer beside the reference, to read by eye.

    uv run python scripts/eye_test.py best=runs/a/answers.jsonl:ncm ar=runs/b/answers.jsonl:ar --out eye.md

The owner's standing rule (docs/STATUS.md, 2026-12-08): before a new training run is proposed, 10
random validation outputs (5 short, 5 long) from the current best model are read beside the AR and
the reference. Short and long are the shortest and longest quarter of references by token count.
Each argument is label=answers.jsonl:model, the files scripts/benchmark.py writes; the reference
and the question come from the first one.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def clip(text: str, words: int) -> str:
    """The start and the end of a long text: failures at the end of an answer stay visible."""
    parts = text.replace("\n", " ").split()
    if len(parts) <= words:
        return " ".join(parts)
    return " ".join(parts[: words - 25]) + " [...] " + " ".join(parts[-25:])


def load(spec: str) -> tuple[str, dict[int, dict]]:
    label, rest = spec.split("=", 1)
    path, model = rest.rsplit(":", 1)
    rows = (json.loads(line) for line in Path(path).open())
    return label, {r["question_id"]: r for r in rows if r["model"] == model}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("answers", nargs="+", help="label=answers.jsonl:model, the model to judge first")
    parser.add_argument("--each", type=int, default=5, help="questions from the short quarter and from the long quarter")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--words", type=int, default=110, help="longer texts show their start and last 25 words")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    sets = [load(spec) for spec in args.answers]
    first = sets[0][1]
    ids = sorted(set.intersection(*(set(rows) for _, rows in sets)))
    low, high = np.quantile([first[i]["reference_tokens"] for i in ids], [0.25, 0.75])
    rng = np.random.default_rng(args.seed)
    picks = [(kind, i) for kind, pool in (("short", [i for i in ids if first[i]["reference_tokens"] <= low]),
                                          ("long", [i for i in ids if first[i]["reference_tokens"] >= high]))
             for i in sorted(rng.choice(pool, args.each, replace=False).tolist())]
    lines = [f"Short: references up to {int(low)} tokens. Long: {int(high)} tokens or more. Seed {args.seed}.", ""]
    for kind, i in picks:
        lines += [f"### Question {i} ({kind}; reference {first[i]['reference_tokens']} tokens)", "",
                  f"Question: {clip(first[i]['question'], args.words)}", "", f"Reference: {clip(first[i]['reference'], args.words)}", ""]
        for label, rows in sets:
            row = rows[i]
            note = f"ROUGE-L {row['rouge_l']:.2f}" + (", ran to the limit" if row.get("hit_limit") else "")
            lines += [f"{label} ({note}): {clip(row['text'], args.words)}", ""]
    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.write_text(text)


if __name__ == "__main__":
    main()
