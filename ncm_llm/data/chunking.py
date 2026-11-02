"""Fit token streams into whole regions, with PAD after the end of the text."""

from collections.abc import Sequence

import numpy as np


def pad_to_regions(ids: Sequence[int], region_size: int, max_regions: int, pad_id: int) -> np.ndarray:
    """One answer -> uint16 array of whole regions.

    Truncates past max_regions; otherwise rounds up to the next whole region and fills
    the tail of the last region with pad_id, which is how the end of the text is marked.
    """
    kept = list(ids)[: region_size * max_regions]
    regions = max(1, -(-len(kept) // region_size))
    out = np.full(regions * region_size, pad_id, dtype=np.uint16)
    out[: len(kept)] = kept
    return out


def chunk_document(
    ids: Sequence[int], region_size: int, max_regions: int, pad_id: int, rng: np.random.Generator
) -> list[np.ndarray]:
    """Cut a document into pieces of a random 1..max_regions regions each.

    Random sizes so the tokenizer sees every canvas size. All pieces are full except
    possibly the last, which ends in PAD where the document ends.
    """
    pieces, start = [], 0
    while start < len(ids):
        size = int(rng.integers(1, max_regions + 1)) * region_size
        pieces.append(pad_to_regions(ids[start : start + size], region_size, max_regions, pad_id))
        start += size
    return pieces
