"""Stream a slice of the corpora, tokenize it, and save it bucketed by region count.

Local dev:  uv run python scripts/prepare_tokenizer_data.py --train-tokens 2000000 --val-tokens 200000
Full run:   python scripts/prepare_tokenizer_data.py --train-tokens 300000000 --val-tokens 2000000
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ncm_llm.data.buckets import BucketWriter  # noqa: E402
from ncm_llm.data.prepare import fill_from_source, plan_split  # noqa: E402
from ncm_llm.data.sources import load_text_tokenizer  # noqa: E402
from ncm_llm.tokenizer import TokenizerConfig  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("data/tokenizer"))
    parser.add_argument("--train-tokens", type=int, default=300_000_000)
    parser.add_argument("--val-tokens", type=int, default=2_000_000)
    parser.add_argument("--sft-share", type=float, default=0.2, help="share of positions from SFT answers")
    parser.add_argument("--cosmopedia-share", type=float, default=0.2, help="share of pretraining from Cosmopedia")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    config = TokenizerConfig()
    tokenizer = load_text_tokenizer()
    rng = np.random.default_rng(args.seed)
    for split, total in (("val", args.val_tokens), ("train", args.train_tokens)):
        writer = BucketWriter(config.region_size, config.max_regions)
        for plan in plan_split(split, total, args.sft_share, args.cosmopedia_share):
            start = time.perf_counter()
            added = fill_from_source(plan, tokenizer, writer, config.pad_id, rng)
            note = "" if added >= plan.tokens else f"  (source ran out, wanted {plan.tokens:,})"
            print(f"{split:5s} {plan.name:17s} {added:>13,} positions in {time.perf_counter() - start:6.1f}s{note}")
        counts = writer.save(args.out / split)
        print(f"{split:5s} saved {sum(counts.values()):,} sequences to {args.out / split}, rows per region count: {counts}")


if __name__ == "__main__":
    main()
