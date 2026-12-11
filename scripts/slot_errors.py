"""When an NCM answer has the right plan, are its wrong tokens wrong words or right words in the
wrong slot? Position-by-position training punishes a right word one slot off as hard as a wrong
word, which is the usual source of doubled and dropped words in parallel generation.

    python scripts/slot_errors.py k6=runs/gap-diag/oracle-6/answers.jsonl --out slots.json

Each argument is name=answers.jsonl, meant for answers made with `benchmark.py --oracle-levels K`
(true codes for the first K levels and the true length), so answer and reference share a canvas.
Answers are tokenized again from their text; only those that come back with the reference's
token count are compared (reported as `answers` against `skipped`), since slots only line up there.
"""

import argparse
import difflib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Offsets far enough away to count how often a wrong token matches the reference by topic alone.
CONTROL_OFFSETS = (8, 9, 10)


def slot_stats(pairs, min_tokens: int = 24) -> dict:
    """pairs: (answer token ids, reference token ids). Counts are over answers on the reference's grid."""
    stats = dict.fromkeys(
        ("answers", "skipped", "tokens", "right_in_slot", "right_aligned", "wrong", "wrong_one_off",
         "wrong_two_off", "doubled", "doubled_on_reference"), 0)
    control = 0.0
    for out, ref in pairs:
        if len(out) != len(ref) or len(ref) < min_tokens:
            stats["skipped"] += 1
            continue
        n = len(ref)
        stats["answers"] += 1
        stats["tokens"] += n
        matcher = difflib.SequenceMatcher(None, ref, out, autojunk=False)
        stats["right_aligned"] += sum(block.size for block in matcher.get_matching_blocks())
        for i in range(n):
            if i and out[i] == out[i - 1] and ref[i] != ref[i - 1]:
                stats["doubled"] += 1
                stats["doubled_on_reference"] += out[i] in (ref[i], ref[i - 1])
            if out[i] == ref[i]:
                stats["right_in_slot"] += 1
                continue
            stats["wrong"] += 1
            near = [any(0 <= j < n and ref[j] == out[i] for j in (i - d, i + d)) for d in range(11)]
            stats["wrong_one_off"] += near[1]
            stats["wrong_two_off"] += near[2] and not near[1]
            control += sum(near[d] for d in CONTROL_OFFSETS) / len(CONTROL_OFFSETS)
    stats["wrong_control_per_offset"] = control
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sets", nargs="+", help="name=answers.jsonl")
    parser.add_argument("--min-tokens", type=int, default=24)
    parser.add_argument("--tokenizer-json", type=Path, default=None, help="a saved text tokenizer, to run offline")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.tokenizer_json:
        from tokenizers import Tokenizer

        text = Tokenizer.from_file(str(args.tokenizer_json))
    else:
        from smolncm.data.sources import load_text_tokenizer

        text = load_text_tokenizer()
    encode = lambda answer: text.encode(answer, add_special_tokens=False).ids  # noqa: E731
    report = {}
    for item in args.sets:
        name, path = item.split("=", 1)
        rows = [json.loads(line) for line in open(path)]
        s = slot_stats(((encode(r["text"]), encode(r["reference"])) for r in rows), args.min_tokens)
        report[name] = s
        wrong, tokens, doubled = max(1, s["wrong"]), max(1, s["tokens"]), max(1, s["doubled"])
        print(
            f"{name}: {s['answers']} of {len(rows)} answers on the reference's grid; "
            f"right in its slot {s['right_in_slot'] / tokens:.1%}, right after alignment {s['right_aligned'] / tokens:.1%}; "
            f"of wrong tokens: one slot off {s['wrong_one_off'] / wrong:.1%}, two off {s['wrong_two_off'] / wrong:.1%}, "
            f"control {s['wrong_control_per_offset'] / wrong:.1%} per offset; doubled {s['doubled'] / tokens:.2%}, "
            f"of which on a reference slot {s['doubled_on_reference'] / doubled:.0%}",
            flush=True,
        )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
