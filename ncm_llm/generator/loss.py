"""Generator loss: cross-entropy per level, every level weighted equally by default (DESIGN.md)."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from ncm_llm.generator.model import GeneratorOutput
from ncm_llm.generator.teacher import IGNORE, TeacherInputs


@dataclass(frozen=True)
class GeneratorLoss:
    total: Tensor
    levels: tuple[Tensor | None, ...]  # mean per level; None when nothing in the batch was graded
    level0: Tensor | None


def generator_loss(output: GeneratorOutput, inputs: TeacherInputs, weighting: str = "level") -> GeneratorLoss:
    """weighting="level": mean over levels, so level 1's few, hard codes count as much as
    level 4's many. weighting="code": every graded code counts the same (an ablation)."""
    levels = tuple(_cross_entropy(logits, labels) for logits, labels in zip(output.level_logits, inputs.labels))
    level0 = None
    if output.level0_logits is not None:
        level0 = _cross_entropy(output.level0_logits, inputs.level0_labels)
    graded = [(loss, int((labels != IGNORE).sum())) for loss, labels in zip(levels, inputs.labels) if loss is not None]
    if weighting == "level":
        parts = [loss for loss, _ in graded]
    elif weighting == "code":
        parts = [torch.stack([loss * count for loss, count in graded]).sum() / sum(c for _, c in graded)] if graded else []
    else:
        raise ValueError(f"weighting must be 'level' or 'code', got {weighting!r}")
    parts += [level0] if level0 is not None else []
    if not parts:
        raise ValueError("nothing in this batch is graded")
    return GeneratorLoss(total=torch.stack(parts).mean(), levels=levels, level0=level0)


def _cross_entropy(logits: Tensor, labels: Tensor) -> Tensor | None:
    if not bool((labels != IGNORE).any()):
        return None
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), labels.reshape(-1), ignore_index=IGNORE)
