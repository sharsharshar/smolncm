"""Score saved benchmark answers: ROUGE-L split into precision and recall with bootstrap intervals,
repetition, length fit, and the AR-minus-NCM gap per question with its interval.

    uv run python scripts/score_answers.py runs/eval1500/ncm1b-vs-ar1b/answers.jsonl [more files] --out scores.json

Works on answers.jsonl from scripts/benchmark.py, so old runs can be rescored without a GPU.
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smolncm.bench import _WORD, bootstrap_interval, regions_needed, repetition, rouge_l_parts  # noqa: E402

BUCKETS = (("1", 1, 1), ("2-4", 2, 4), ("5-8", 5, 8), ("9-16", 9, 16))


def score_rows(rows: list[dict], region_size: int = 32) -> dict:
    parts = [rouge_l_parts(r["text"], r["reference"]) for r in rows]
    reps = [repetition(r["text"]) for r in rows]
    f1 = [p[2] for p in parts]
    # Cut each answer to the reference's word count: what F1 would be if only trailing bloat were removed.
    cut = [rouge_l_parts(" ".join(_WORD.findall(r["text"])[: len(_WORD.findall(r["reference"]))]), r["reference"])[2]
           for r in rows]
    by_length = {}
    for name, low, high in BUCKETS:
        sel = [f for f, r in zip(f1, rows) if low <= regions_needed(r["reference_tokens"], region_size) <= high]
        if sel:
            by_length[name] = {"n": len(sel), "rouge_l": float(np.mean(sel))}
    return {
        "n": len(rows),
        "rouge_l": float(np.mean(f1)), "rouge_l_95": bootstrap_interval(f1),
        "precision": float(np.mean([p[0] for p in parts])), "recall": float(np.mean([p[1] for p in parts])),
        "rouge_l_cut_to_reference": float(np.mean(cut)),
        "doubled_words": float(np.mean([x["doubled_words"] for x in reps])),
        "repeated_bigrams": float(np.mean([x["repeated_bigrams"] for x in reps])),
        "median_length_ratio": statistics.median(r["tokens"] / max(1, r["reference_tokens"]) for r in rows),
        "hit_limit": float(np.mean([bool(r.get("hit_limit")) for r in rows])),
        "seconds": float(np.mean([r["seconds"] for r in rows])),
        "by_reference_regions": by_length,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("answers", type=Path, nargs="+", help="answers.jsonl files from scripts/benchmark.py")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    report = {}
    for path in args.answers:
        rows = [json.loads(line) for line in path.open()]
        name = path.parent.name
        by_model = {m: sorted((r for r in rows if r["model"] == m), key=lambda r: r["question_id"])
                    for m in sorted({r["model"] for r in rows})}
        entry = {m: score_rows(rs) for m, rs in by_model.items()}
        if {"ncm", "ar"} <= by_model.keys():
            ar = {r["question_id"]: r for r in by_model["ar"]}
            gap = [rouge_l_parts(ar[r["question_id"]]["text"], r["reference"])[2] - rouge_l_parts(r["text"], r["reference"])[2]
                   for r in by_model["ncm"] if r["question_id"] in ar]
            entry["ar_minus_ncm"] = {"rouge_l": float(np.mean(gap)), "rouge_l_95": bootstrap_interval(gap)}
        report[name] = entry

    for name, entry in report.items():
        for model in ("ncm", "ar"):
            if model in entry:
                s = entry[model]
                lo, hi = s["rouge_l_95"]
                buckets = " / ".join(f"{v['rouge_l']:.3f}" for v in s["by_reference_regions"].values())
                print(f"{name:<20} {model:<4} n={s['n']:<5} ROUGE-L {s['rouge_l']:.3f} [{lo:.3f}, {hi:.3f}]  "
                      f"P {s['precision']:.3f} R {s['recall']:.3f}  cut {s['rouge_l_cut_to_reference']:.3f}  "
                      f"doubled {100 * s['doubled_words']:.1f}%  rep-bigram {100 * s['repeated_bigrams']:.1f}%  "
                      f"len {s['median_length_ratio']:.2f}x  limit {100 * s['hit_limit']:.0f}%  by length {buckets}")
        if "ar_minus_ncm" in entry:
            g = entry["ar_minus_ncm"]
            print(f"{name:<20} AR - NCM {g['rouge_l']:+.3f} [{g['rouge_l_95'][0]:+.3f}, {g['rouge_l_95'][1]:+.3f}]")
    if args.out:
        args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
