"""Build a distilled SFT set: the prepared questions with an AR teacher's answers as the canvases.

    python scripts/build_distilled_sft.py --sft data/generator/sft --teacher runs/kd/teacher --out data/generator/sft-kd

Writes <out>/train (the teacher's answers) and copies <sft>/val unchanged, so training evaluates
and the benchmark asks on the dataset's own answers. --with-reference also keeps the original
training pairs beside the teacher's, so every question appears with both answers.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smolncm.data.pairs import PairDataset, PairWriter  # noqa: E402
from smolncm.data.splitting import SplitConfig  # noqa: E402
from smolncm.distill import load_teacher, write_distilled  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sft", type=Path, default=Path("data/generator/sft"), help="the prepared set, with train/ and val/")
    parser.add_argument("--teacher", type=Path, required=True, help="chunks from scripts/distill_answers.py on <sft>/train")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--looped", choices=("reference", "drop"), default="reference",
                        help="where the teacher ran to the token limit: keep the dataset's answer, or leave the question out")
    parser.add_argument("--with-reference", action="store_true", help="keep the original training pairs as a second part")
    args = parser.parse_args()

    config = SplitConfig()
    data = PairDataset(args.sft / "train")
    writer = PairWriter(data.region_size, data.max_regions)
    counts = write_distilled(data, load_teacher(args.teacher), writer, config.pad_id, looped=args.looped)
    teacher_meta = json.loads((args.teacher / "meta.json").read_text()) if (args.teacher / "meta.json").exists() else {}
    writer.save(args.out / "train" / "teacher", extra_meta={"distilled": counts, "looped": args.looped, "teacher": teacher_meta})
    if args.with_reference:
        shutil.copytree(args.sft / "train", args.out / "train" / "reference", dirs_exist_ok=True)
    shutil.copytree(args.sft / "val", args.out / "val", dirs_exist_ok=True)
    total = sum(counts.values())
    print(f"{total:,} questions: {counts['teacher']:,} with the teacher's answer ({counts['teacher'] / total:.1%}), "
          f"{counts['reference']:,} kept the dataset's, {counts['dropped']:,} dropped"
          + ("; original pairs kept as a second part" if args.with_reference else ""))
    print(f"canvas tokens {writer.canvas_tokens:,} (original {data.canvas_tokens:,})")


if __name__ == "__main__":
    main()
