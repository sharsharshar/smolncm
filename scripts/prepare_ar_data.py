"""AR baseline pretraining data: the same documents the NCM generator used, packed for AR.

Run after:  scripts/prepare_generator_data.py --stage pretrain
Usage:      python scripts/prepare_ar_data.py --workers 16
"""

import argparse
import multiprocessing
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smolncm.data.prepare_ar import DocumentPlan, plan_from_pairs, read_documents, save_tokens  # noqa: E402
from smolncm.data.sources import load_text_tokenizer  # noqa: E402

EOS_ID = 0  # cosmo2's end-of-text, SmolLM2's document separator


def run(plan: DocumentPlan, out: Path) -> tuple[str, int, int, float]:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    start = time.perf_counter()
    tokens = read_documents(plan, load_text_tokenizer(), EOS_ID)
    save_tokens(tokens, out / plan.name, plan)
    return plan.name, plan.documents, len(tokens), time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", type=Path, default=Path("data/generator/pretrain"))
    parser.add_argument("--out", type=Path, default=Path("data/ar/pretrain"))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()
    jobs = []
    for split in ("val", "train"):
        jobs += [(plan, args.out / split) for plan in plan_from_pairs(args.pairs / split)]
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for name, documents, tokens, seconds in pool.starmap(run, jobs):
            print(f"{name:24s} {documents:>10,} documents -> {tokens:>14,} tokens in {seconds:6.1f}s")


if __name__ == "__main__":
    main()
