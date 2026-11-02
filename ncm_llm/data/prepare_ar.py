"""AR baseline pretraining data: exactly the documents the NCM generator used, packed into windows.

Each NCM pretraining part records its source files and how many documents it used, so the
AR side reads the same documents in the same order. Documents are joined with the
end-of-text token, the way SmolLM2 itself was pretrained.
"""

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from ncm_llm.data.sources import iter_column

Reader = Callable[[str, str], Iterator[list]]
_META = "meta.json"


@dataclass(frozen=True)
class DocumentPlan:
    name: str
    files: tuple[str, ...]
    documents: int


def plan_from_pairs(pairs_dir: Path) -> list[DocumentPlan]:
    """One plan per NCM pretraining part under pairs_dir."""
    plans = []
    for meta_path in sorted(pairs_dir.glob(f"**/{_META}")):
        meta = json.loads(meta_path.read_text())
        if "documents" not in meta:
            raise ValueError(f"{meta_path} has no document count; re-run scripts/prepare_generator_data.py --stage pretrain")
        plans.append(DocumentPlan(str(meta_path.parent.relative_to(pairs_dir)), tuple(meta["source_files"]), meta["documents"]))
    if not plans:
        raise FileNotFoundError(f"no NCM pretraining parts under {pairs_dir}")
    return plans


def read_documents(plan: DocumentPlan, tokenizer: Tokenizer, eos_id: int, read: Reader = iter_column) -> np.ndarray:
    """The plan's documents as one token stream, each followed by end-of-text.

    Skips empty documents exactly like the NCM prep does, so the count lines up."""
    pieces, taken = [], 0
    for path in plan.files:
        for texts in read(path, "text"):
            texts = [t for t in texts if t][: plan.documents - taken]
            for encoding in tokenizer.encode_batch(texts):
                pieces.append(np.asarray(encoding.ids + [eos_id], dtype=np.uint16))
            taken += len(texts)
            if taken >= plan.documents:
                return np.concatenate(pieces)
    raise ValueError(f"{plan.name}: wanted {plan.documents} documents, found only {taken}")


def save_tokens(tokens: np.ndarray, directory: Path, plan: DocumentPlan) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "tokens.npy", tokens)
    meta = {"documents": plan.documents, "tokens": int(len(tokens)), "source_files": list(plan.files)}
    (directory / _META).write_text(json.dumps(meta, indent=2))


class TokenWindows:
    """Random fixed-length windows from packed token streams (one per part)."""

    def __init__(self, directory: Path) -> None:
        paths = sorted(directory.glob("**/tokens.npy"))
        if not paths:
            raise FileNotFoundError(f"no tokens.npy under {directory}; run scripts/prepare_ar_data.py first")
        self.streams = [np.load(p, mmap_mode="r") for p in paths]
        sizes = np.array([len(s) for s in self.streams], dtype=np.float64)
        self._share = sizes / sizes.sum()

    @property
    def tokens(self) -> int:
        return int(sum(len(s) for s in self.streams))

    def sample(self, batch: int, length: int, rng: np.random.Generator) -> torch.Tensor:
        rows = []
        for stream_index in rng.choice(len(self.streams), size=batch, p=self._share):
            stream = self.streams[stream_index]
            if len(stream) < length:
                raise ValueError(f"a part has {len(stream)} tokens, fewer than one {length}-token window")
            start = int(rng.integers(0, len(stream) - length + 1))
            rows.append(stream[start : start + length])
        return torch.from_numpy(np.stack(rows).astype(np.int64))

    def fixed_batches(self, batch: int, length: int, count: int) -> list[torch.Tensor]:
        """The first windows of the first stream long enough, for evaluation."""
        stream = next((s for s in self.streams if len(s) >= length * batch * count), max(self.streams, key=len))
        windows = len(stream) // length
        rows = [stream[i * length : (i + 1) * length] for i in range(min(windows, batch * count))]
        return [torch.from_numpy(np.stack(rows[i : i + batch]).astype(np.int64)) for i in range(0, len(rows), batch)]
