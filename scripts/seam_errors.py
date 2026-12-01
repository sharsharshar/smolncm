"""Do an NCM answer's glitches pile up where two 32-token regions meet? The tokenizer builds each
region alone, so a seam is the one place neighbouring tokens were never fitted together.

    python scripts/seam_errors.py ncm=runs/x/answers.jsonl:ncm ar=runs/y/answers.jsonl:ar --out seams.json

Each argument is name=path:model. Answers are tokenized again from their text, so positions are
those of generation only as far as decoding and re-encoding agree (reported as `length_match`).
For every token position p it counts a doubled token (the same token as at p - 1) and reports the
rate at seams (p a multiple of the region size) and inside regions. The AR has no seams, so its
two rates give the size of any difference that is only position, not seams.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def seam_rates(rows: list[dict], encode, region: int) -> dict:
    seam, inside, seam_n, inside_n, matched = 0, 0, 0, 0, 0
    by_slot = [[0, 0] for _ in range(region)]
    for row in rows:
        ids = encode(row["text"])
        matched += len(ids) == row["tokens"]
        for p in range(1, len(ids)):
            doubled = ids[p] == ids[p - 1]
            by_slot[p % region][0] += doubled
            by_slot[p % region][1] += 1
            if p % region == 0:
                seam, seam_n = seam + doubled, seam_n + 1
            else:
                inside, inside_n = inside + doubled, inside_n + 1
    return {
        "answers": len(rows), "length_match": matched / max(1, len(rows)),
        "doubled_at_seams": seam / max(1, seam_n), "doubled_inside": inside / max(1, inside_n),
        "seam_positions": seam_n, "inside_positions": inside_n,
        "doubled_by_slot": [round(d / max(1, n), 5) for d, n in by_slot],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sets", nargs="+", help="name=answers.jsonl:model")
    parser.add_argument("--region-size", type=int, default=32)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    from smolncm.data.sources import load_text_tokenizer

    text = load_text_tokenizer()
    encode = lambda answer: text.encode(answer, add_special_tokens=False).ids  # noqa: E731
    report = {}
    for item in args.sets:
        name, source = item.split("=", 1)
        path, which = source.rsplit(":", 1)
        rows = [r for r in map(json.loads, open(path)) if r["model"] == which]
        report[name] = seam_rates(rows, encode, args.region_size)
        print(name, {k: v for k, v in report[name].items() if k != "doubled_by_slot"}, flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
