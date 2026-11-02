"""Turn stored (prompt, canvas) pairs into generator batches, including SFT's canvas mix."""

from dataclasses import dataclass

import numpy as np
import torch

from ncm_llm.data.pairs import PairBatch
from ncm_llm.generator.teacher import GeneratorBatch


@dataclass(frozen=True)
class CanvasMix:
    """How often an SFT canvas is exact, too big or too small (DESIGN.md: 60 / 25 / 15).
    Too big beats too small because level 0 leans long, so that's what level 1 mostly sees."""

    exact: float = 0.6
    too_big: float = 0.25
    too_small: float = 0.15
    max_extra: int = 3
    max_fewer: int = 2

    def __post_init__(self) -> None:
        if abs(self.exact + self.too_big + self.too_small - 1.0) > 1e-6:
            raise ValueError("canvas mix shares must add up to 1")


def sample_canvas_regions(true: np.ndarray, mix: CanvasMix, max_regions: int, rng: np.random.Generator) -> np.ndarray:
    kind = rng.choice(3, size=len(true), p=[mix.exact, mix.too_big, mix.too_small])
    bigger = np.minimum(max_regions, true + rng.integers(1, mix.max_extra + 1, len(true)))
    smaller = np.maximum(1, true - rng.integers(1, mix.max_fewer + 1, len(true)))
    return np.where(kind == 1, bigger, np.where(kind == 2, smaller, true))


def to_generator_batch(
    pairs: PairBatch, stage: str, max_regions: int, pad_id: int, rng: np.random.Generator, mix: CanvasMix = CanvasMix()
) -> GeneratorBatch:
    """Pretraining: the canvas is exactly the stored chunk and level 0 isn't graded.
    SFT: the canvas size comes from the mix and level 0 learns the true region count."""
    batch = pairs.canvas.shape[0]
    true = np.full(batch, pairs.regions)
    if stage == "pretrain":
        canvas, labeled = true, False
    elif stage == "sft":
        canvas, labeled = sample_canvas_regions(true, mix, max_regions, rng), True
    else:
        raise ValueError(f"stage must be pretrain or sft, got {stage!r}")
    width = int(max(canvas.max(), pairs.regions))
    region_size = pairs.canvas.shape[1] // pairs.regions
    answer = torch.full((batch, width * region_size), pad_id, dtype=torch.long)
    answer[:, : pairs.canvas.shape[1]] = pairs.canvas
    return GeneratorBatch(
        prompt=pairs.prompt,
        prompt_len=pairs.prompt_len,
        answer=answer,
        true_regions=torch.from_numpy(true),
        canvas_regions=torch.from_numpy(canvas),
        length_labeled=torch.full((batch,), labeled),
    )


def to_device(batch: GeneratorBatch, device: str) -> GeneratorBatch:
    return GeneratorBatch(*(t.to(device, non_blocking=True) for t in (
        batch.prompt, batch.prompt_len, batch.answer, batch.true_regions, batch.canvas_regions, batch.length_labeled,
    )))
