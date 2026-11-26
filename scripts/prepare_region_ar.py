"""Turn SFT pairs into region-autoregressive examples (see smolncm/data/region_ar.py).

    uv run python scripts/prepare_region_ar.py --src data/generator/sft --out data/generator/sft-region

Train with scripts/train_generator.py --stage pretrain (one exact region, level 0 unused) and
answer with scripts/benchmark.py --by-region.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smolncm.data.region_ar import convert  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, default=Path("data/generator/sft"))
    parser.add_argument("--out", type=Path, default=Path("data/generator/sft-region"))
    parser.add_argument("--pad-id", type=int, default=0)
    args = parser.parse_args()
    for split in ("train", "val"):
        rows = convert(args.src / split, args.out / split, args.pad_id)
        print(split, rows)


if __name__ == "__main__":
    main()
