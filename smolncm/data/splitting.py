"""Split pretraining documents into (prompt, canvas) pairs at sentence breaks."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from smolncm.data.chunking import pad_to_regions

_SENTENCE_END = frozenset(".!?\n")


@dataclass(frozen=True)
class SplitConfig:
    region_size: int = 32
    max_regions: int = 16
    pad_id: int = 0
    max_prompt: int = 1024
    empty_prompt_share: float = 0.1  # practice writing from nothing; enables guidance later


def sentence_starts(text: str, offsets: Sequence[tuple[int, int]]) -> np.ndarray:
    """Token indices where a sentence or paragraph begins, always including 0.

    A token starts a sentence when the previous token's text ends in . ! ? or a newline.
    Abbreviations like "e.g." give false breaks, which only means a slightly odd cut.
    """
    if not offsets:
        return np.zeros(1, dtype=np.int64)
    ends = [text[end - 1] in _SENTENCE_END if end > 0 else False for _, end in offsets]
    after_end = np.flatnonzero(np.array(ends[:-1], dtype=bool)) + 1
    return np.concatenate([np.zeros(1, dtype=np.int64), after_end])


def split_document(
    ids: Sequence[int],
    starts: np.ndarray,
    question_lengths: np.ndarray,
    config: SplitConfig,
    rng: np.random.Generator,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """(prompt, canvas) pairs covering the document.

    Each canvas starts at a sentence start and is a random 1..max_regions regions long (PAD
    after the document's end). Its prompt is the text just before it, beginning at a
    sentence start, about as long as a real SFT question. The next canvas begins at the
    first sentence start after this one ends, so a few sentence tails go unpredicted.
    """
    ids = np.asarray(ids, dtype=np.uint16)
    pairs, index = [], 0
    while index < len(starts):
        begin = int(starts[index])
        size = int(rng.integers(1, config.max_regions + 1)) * config.region_size
        canvas = pad_to_regions(ids[begin : begin + size], config.region_size, config.max_regions, config.pad_id)
        target = 0 if rng.random() < config.empty_prompt_share else int(rng.choice(question_lengths))
        first = _prompt_start(starts, index, begin, min(target, config.max_prompt))
        prompt = ids[first:begin][-config.max_prompt :]
        pairs.append((prompt, canvas))
        index = int(np.searchsorted(starts, begin + size, side="left"))
    return pairs


def _prompt_start(starts: np.ndarray, index: int, begin: int, target: int) -> int:
    """The sentence start nearest to `target` tokens before `begin` (never after it)."""
    if target <= 0 or index == 0:
        return begin
    earlier = starts[:index]  # sentence starts strictly before this canvas
    return int(earlier[np.argmin(np.abs(earlier - (begin - target)))])
