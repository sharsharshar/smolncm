"""Build the tokenizer's training data: pretraining text plus SFT answers, in whole regions."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
from tokenizers import Tokenizer

from smolncm.data.buckets import BucketWriter
from smolncm.data.chunking import chunk_document, pad_to_regions
from smolncm.data.sources import (
    COSMOPEDIA_SHARDS,
    FINEWEB_SHARDS,
    cosmopedia_file,
    fineweb_file,
    first_answer,
    iter_column,
    smoltalk_files,
)

Reader = Callable[[str, str], Iterator[list]]


@dataclass(frozen=True)
class SourcePlan:
    name: str
    files: tuple[str, ...]
    column: str
    is_answer: bool  # answers are padded whole; documents are cut into random-size pieces
    tokens: int  # budget in positions, PAD included


def plan_split(split: str, total_tokens: int, sft_share: float, cosmopedia_share: float) -> list[SourcePlan]:
    """Sources and token budgets for one split. The last shard of each corpus is held out for val."""
    if not 0 <= sft_share <= 1 or not 0 <= cosmopedia_share <= 1:
        raise ValueError("shares must be between 0 and 1")
    pretraining = total_tokens * (1 - sft_share)
    if split == "train":
        fineweb = tuple(fineweb_file(i) for i in range(FINEWEB_SHARDS - 1))
        cosmopedia = tuple(cosmopedia_file(i) for i in range(COSMOPEDIA_SHARDS - 1))
        smoltalk = tuple(smoltalk_files("train"))
    elif split == "val":
        fineweb = (fineweb_file(FINEWEB_SHARDS - 1),)
        cosmopedia = (cosmopedia_file(COSMOPEDIA_SHARDS - 1),)
        smoltalk = tuple(smoltalk_files("test"))
    else:
        raise ValueError(f"split must be train or val, got {split!r}")
    return [
        SourcePlan("fineweb-edu", fineweb, "text", False, int(pretraining * (1 - cosmopedia_share))),
        SourcePlan("cosmopedia", cosmopedia, "text", False, int(pretraining * cosmopedia_share)),
        SourcePlan("smoltalk-answers", smoltalk, "messages", True, int(total_tokens * sft_share)),
    ]


def fill_from_source(
    plan: SourcePlan,
    tokenizer: Tokenizer,
    writer: BucketWriter,
    pad_id: int,
    rng: np.random.Generator,
    read: Reader = iter_column,
) -> int:
    """Add sequences from one source until its budget is used. Returns positions added,
    which is less than the budget only if the source ran out."""
    added = 0
    if plan.tokens <= 0:
        return added
    for path in plan.files:
        for values in read(path, plan.column):
            texts = [first_answer(v) for v in values] if plan.is_answer else values
            for encoding in tokenizer.encode_batch([t for t in texts if t]):
                if plan.is_answer:
                    pieces = [pad_to_regions(encoding.ids, writer.region_size, writer.max_regions, pad_id)]
                else:
                    pieces = chunk_document(encoding.ids, writer.region_size, writer.max_regions, pad_id, rng)
                for piece in pieces:
                    writer.add(piece)
                    added += len(piece)
                    if added >= plan.tokens:
                        return added
    return added
