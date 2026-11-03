"""Build the generator's data: pretraining (prompt, canvas) pairs and SFT question/answer pairs.

Local dev:   uv run python scripts/prepare_generator_data.py --stage pretrain --train-tokens 2000000 --val-tokens 200000
             uv run python scripts/prepare_generator_data.py --stage sft
Full run:    python scripts/prepare_generator_data.py --stage pretrain --train-tokens 10000000000 --workers 16
"""

import argparse
import json
import math
import multiprocessing
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ncm_llm.data.pairs import PairWriter  # noqa: E402
from ncm_llm.data.prepare_generator import fill_pretraining, fill_sft, question_lengths  # noqa: E402
from ncm_llm.data.sources import (  # noqa: E402
    COSMOPEDIA_SHARDS,
    FINEWEB_SHARDS,
    cosmopedia_file,
    fineweb_file,
    load_text_tokenizer,
    smoltalk_files,
)
from ncm_llm.data.splitting import SplitConfig  # noqa: E402

# Rough canvas positions one shard yields, only used to decide how many shards to open.
FINEWEB_PER_SHARD = 700_000_000
COSMOPEDIA_PER_SHARD = 250_000_000


@dataclass(frozen=True)
class Job:
    name: str
    files: tuple[str, ...]
    budget: int
    out: Path
    seed: int


def run_job(job: Job, lengths: np.ndarray) -> tuple[str, int, float]:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    meta = job.out / "meta.json"
    if meta.exists():  # finished by an earlier run (meta.json is written last)
        return job.name, json.loads(meta.read_text())["canvas_tokens"], 0.0
    start = time.perf_counter()
    config = SplitConfig()
    writer = PairWriter(config.region_size, config.max_regions)
    added, documents = fill_pretraining(job.files, job.budget, load_text_tokenizer(), writer, lengths, config,
                                        np.random.default_rng(job.seed))
    # The AR baseline reads exactly these documents back (scripts/prepare_ar_data.py).
    writer.save(job.out, {"source_files": list(job.files), "documents": documents})
    return job.name, added, time.perf_counter() - start


def pretraining_jobs(out: Path, train_tokens: int, val_tokens: int, cosmopedia_share: float, seed: int) -> list[Job]:
    jobs = [
        Job("val-fineweb", (fineweb_file(FINEWEB_SHARDS - 1),), int(val_tokens * (1 - cosmopedia_share)), out / "val" / "fineweb", seed),
        Job("val-cosmopedia", (cosmopedia_file(COSMOPEDIA_SHARDS - 1),), int(val_tokens * cosmopedia_share), out / "val" / "cosmopedia", seed + 1),
    ]
    for name, budget, per_shard, file_of, available in (
        ("fineweb", train_tokens * (1 - cosmopedia_share), FINEWEB_PER_SHARD, fineweb_file, FINEWEB_SHARDS - 1),
        ("cosmopedia", train_tokens * cosmopedia_share, COSMOPEDIA_PER_SHARD, cosmopedia_file, COSMOPEDIA_SHARDS - 1),
    ):
        shards = min(available, max(1, math.ceil(budget / 40_000_000)))
        for shard in range(shards):
            jobs.append(Job(f"train-{name}-{shard:03d}", (file_of(shard),), int(budget / shards),
                            out / "train" / f"{name}-{shard:03d}", seed + 100 + len(jobs)))
    return jobs


def prepare_pretraining(args: argparse.Namespace) -> None:
    tokenizer = load_text_tokenizer()
    lengths = question_lengths(tokenizer, smoltalk_files("train"), limit=100_000)
    print(f"sampling prompt lengths from {len(lengths):,} real questions (median {int(np.median(lengths))})")
    jobs = pretraining_jobs(args.out, args.train_tokens, args.val_tokens, args.cosmopedia_share, args.seed)
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for name, added, seconds in pool.starmap(run_job, [(job, lengths) for job in jobs]):
            print(f"{name:24s} {added:>14,} canvas positions in {seconds:7.1f}s")


def prepare_sft(args: argparse.Namespace) -> None:
    tokenizer = load_text_tokenizer()
    config = SplitConfig()
    for split, files in (("val", smoltalk_files("test")), ("train", smoltalk_files("train"))):
        writer = PairWriter(config.region_size, config.max_regions)
        limit = args.sft_limit if split == "train" else (args.sft_limit and max(50, args.sft_limit // 10))
        kept, skipped = fill_sft(files, tokenizer, writer, config, limit=limit)
        writer.save(args.out / split)
        print(f"sft {split:5s}: kept {kept:,} pairs, skipped {skipped:,} (answer > 512 or question > 1024 tokens)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("pretrain", "sft"), required=True)
    parser.add_argument("--out", type=Path, default=None, help="default: data/generator/<stage>")
    parser.add_argument("--train-tokens", type=int, default=10_000_000_000)
    parser.add_argument("--val-tokens", type=int, default=5_000_000)
    parser.add_argument("--cosmopedia-share", type=float, default=0.2)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sft-limit", type=int, default=None, help="stop after this many SFT pairs (rehearsals)")
    args = parser.parse_args()
    args.out = args.out or Path("data/generator") / args.stage
    (prepare_pretraining if args.stage == "pretrain" else prepare_sft)(args)


if __name__ == "__main__":
    main()
