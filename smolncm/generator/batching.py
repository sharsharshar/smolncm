"""Turn stored (prompt, canvas) pairs into generator batches, including SFT's canvas mix."""

from dataclasses import dataclass, replace

import numpy as np
import torch

from smolncm.data.pairs import PairBatch
from smolncm.generator.teacher import GeneratorBatch


@dataclass(frozen=True)
class CanvasMix:
    """How often an SFT canvas is exact, too big or too small (DESIGN.md: 60 / 25 / 15).
    Too big beats too small because level 0 leans long, so that's what level 1 mostly sees."""

    exact: float = 0.6
    too_big: float = 0.25
    too_small: float = 0.15
    max_extra: int = 3
    max_fewer: int = 2
    # When set, (canvas regions - true regions, probability) pairs replace the shares above, so
    # level 1 trains on the sizes level 0 really asks for (scripts/level0_offsets.py).
    offsets: tuple[tuple[int, float], ...] = ()

    def __post_init__(self) -> None:
        if abs(self.exact + self.too_big + self.too_small - 1.0) > 1e-6:
            raise ValueError("canvas mix shares must add up to 1")
        if self.offsets and abs(sum(p for _, p in self.offsets) - 1.0) > 1e-6:
            raise ValueError("canvas offset probabilities must add up to 1")


def mix_offsets(mix: CanvasMix) -> dict[int, float]:
    """The offset distribution the three shares imply (extra and fewer regions are uniform)."""
    out = {0: mix.exact}
    for k in range(1, mix.max_extra + 1):
        out[k] = mix.too_big / mix.max_extra
    for k in range(1, mix.max_fewer + 1):
        out[-k] = mix.too_small / mix.max_fewer
    return out


def blend_offsets(counts: dict[int, int], base: CanvasMix, weight: float, lowest: int, highest: int
                  ) -> tuple[tuple[int, float], ...]:
    """`weight` of the measured offsets plus the rest of `base`'s, tails clipped to [lowest, highest].

    The blend keeps every offset the old mix trained on, so the mix does not chase one model's
    level 0 exactly; the new model's level 0 will err somewhat differently.
    """
    total = sum(counts.values())
    out: dict[int, float] = {}
    for offset, n in counts.items():
        k = min(highest, max(lowest, offset))
        out[k] = out.get(k, 0.0) + weight * n / total
    for k, p in mix_offsets(base).items():
        out[k] = out.get(k, 0.0) + (1 - weight) * p
    return tuple(sorted(out.items()))


def sample_canvas_regions(true: np.ndarray, mix: CanvasMix, max_regions: int, rng: np.random.Generator) -> np.ndarray:
    if mix.offsets:
        values, probs = zip(*mix.offsets)
        offset = rng.choice(np.array(values), size=len(true), p=np.array(probs) / sum(probs))
        return np.clip(true + offset, 1, max_regions)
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


def empty_some_prompts(batch: GeneratorBatch, rate: float, rng: np.random.Generator) -> GeneratorBatch:
    """Hide the question on a share of the examples, so the model also learns to write an answer
    with nothing asked: that is the pass guidance compares against. Level 0 isn't graded on those
    examples, because generation never asks for a length without the question.
    Rate 0 draws nothing from rng, so runs made before this option resume exactly."""
    if rate <= 0:
        return batch
    gone = torch.from_numpy(rng.random(len(batch.prompt_len)) < rate)
    return replace(batch, prompt_len=batch.prompt_len.masked_fill(gone, 0), length_labeled=batch.length_labeled & ~gone)


def to_device(batch: GeneratorBatch, device: str) -> GeneratorBatch:
    return GeneratorBatch(*(t.to(device, non_blocking=True) for t in (
        batch.prompt, batch.prompt_len, batch.answer, batch.true_regions, batch.canvas_regions, batch.length_labeled,
    )))
