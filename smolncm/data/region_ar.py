"""Region-autoregressive NCM baseline data: each SFT answer becomes one one-region example per
region, with the question plus the answer so far as the prompt. The model then writes one region
at a time and needs no level 0, BLANK or MORE: the first region holding a PAD ends the answer."""

from pathlib import Path

import numpy as np

from smolncm.data.pairs import PairDataset, PairWriter


def region_examples(prompt: np.ndarray, canvas: np.ndarray, region_size: int, max_regions: int,
                    pad_id: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """(prompt so far, next region) for every region of one answer."""
    end = int(np.argmax(canvas == pad_id)) if (canvas == pad_id).any() else len(canvas)
    regions = max(1, -(-end // region_size))
    out = [(np.concatenate([prompt, canvas[: k * region_size]]), canvas[k * region_size : (k + 1) * region_size])
           for k in range(regions)]
    if end == regions * region_size and regions < max_regions:
        # The answer fills its last region exactly, so the stop has to be its own all-PAD region.
        out.append((np.concatenate([prompt, canvas[:end]]), np.full(region_size, pad_id, dtype=canvas.dtype)))
    return out


def convert(source: Path, out: Path, pad_id: int) -> dict[int, int]:
    data = PairDataset(source)
    writer = PairWriter(data.region_size, data.max_regions)
    for group in data.groups:
        for row in range(len(group.canvas)):
            prompt = np.asarray(group.prompts[group.offsets[row] : group.offsets[row + 1]])
            for p, region in region_examples(prompt, np.asarray(group.canvas[row]), data.region_size, data.max_regions, pad_id):
                writer.add(p, region)
    return writer.save(out, {"source": str(source), "kind": "region-autoregressive"})
