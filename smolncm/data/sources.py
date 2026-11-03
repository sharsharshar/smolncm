"""Streaming text from the Hugging Face datasets we train on.

Files are read with HTTP range requests, so taking a slice of a 2.4 GB shard only
downloads the row groups actually used.
"""

from collections.abc import Iterator

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from tokenizers import Tokenizer

TEXT_TOKENIZER = "HuggingFaceTB/cosmo2-tokenizer"
FINEWEB_SHARDS = 234
COSMOPEDIA_SHARDS = 104


def fineweb_file(shard: int) -> str:
    return f"datasets/HuggingFaceTB/smollm-corpus/fineweb-edu-dedup/train-{shard:05d}-of-{FINEWEB_SHARDS:05d}.parquet"


def cosmopedia_file(shard: int) -> str:
    return f"datasets/HuggingFaceTB/smollm-corpus/cosmopedia-v2/train-{shard:05d}-of-{COSMOPEDIA_SHARDS:05d}.parquet"


def smoltalk_files(split: str) -> list[str]:
    if split == "train":
        return [f"datasets/HuggingFaceTB/smol-smoltalk/data/train-{i:05d}-of-00004.parquet" for i in range(4)]
    if split == "test":
        return ["datasets/HuggingFaceTB/smol-smoltalk/data/test-00000-of-00001.parquet"]
    raise ValueError(f"smol-smoltalk has train and test splits, not {split!r}")


def load_text_tokenizer() -> Tokenizer:
    tokenizer = Tokenizer.from_pretrained(TEXT_TOKENIZER)
    # PAD is ID 0 everywhere in the model; make sure it is really the end-of-text token.
    if tokenizer.token_to_id("<|endoftext|>") != 0:
        raise RuntimeError(f"{TEXT_TOKENIZER} no longer maps <|endoftext|> to ID 0")
    return tokenizer


def iter_column(path: str, column: str, batch_rows: int = 512, fs: HfFileSystem | None = None) -> Iterator[list]:
    """Yield lists of values from one column of a remote parquet file, batch by batch."""
    fs = fs or HfFileSystem()
    with fs.open(path, "rb") as handle:
        for batch in pq.ParquetFile(handle).iter_batches(batch_size=batch_rows, columns=[column]):
            yield batch.column(0).to_pylist()


def first_answer(messages: list[dict]) -> str | None:
    """The first assistant reply of a conversation, or None if there is none."""
    return next((m["content"] for m in messages if m.get("role") == "assistant" and m.get("content")), None)
