"""Teacher-forced training inputs: each level's canvas is built from the (corrupted) true
codes of the levels before it, and every level is predicted in one pass."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from smolncm.generator.config import GeneratorConfig
from smolncm.generator.model import GeneratorOutput, LevelBlock, NCMGenerator
from smolncm.tokenizer import NCMTokenizer
from smolncm.tokenizer.multiscale import nearest

IGNORE = -100


@dataclass(frozen=True)
class GeneratorBatch:
    """One bucket of examples. In pretraining canvas_regions == true_regions and nothing is
    length-labeled; in SFT the canvas size is drawn from the exact / too big / too small mix."""

    prompt: Tensor  # (B, P) token IDs, padded with PAD past prompt_len
    prompt_len: Tensor  # (B,)
    answer: Tensor  # (B, R * region_size) token IDs, PAD after each answer's end
    true_regions: Tensor  # (B,) regions the answer really needs
    canvas_regions: Tensor  # (B,) regions the canvas is given
    length_labeled: Tensor  # (B,) bool: grade level 0 on this example


@dataclass(frozen=True)
class TeacherInputs:
    canvases: tuple[Tensor, ...]  # per level: (B, n_k, canvas_dim) input canvas
    valid: tuple[Tensor, ...]  # per level: (B, n_k) bool, positions that exist
    labels: tuple[Tensor, ...]  # per level: (B, n_k) target IDs, IGNORE where not graded
    level0_labels: Tensor  # (B,) region count - 1, IGNORE where not graded


@torch.no_grad()
def build_teacher_inputs(
    batch: GeneratorBatch,
    tokenizer: NCMTokenizer,
    config: GeneratorConfig,
    corrupt: bool = True,
    generator: torch.Generator | None = None,
) -> TeacherInputs:
    _check_matching_layout(tokenizer, config)
    # The tokenizer is region-local, so encoding the PAD-only regions past an answer's end
    # cannot change the codes of its real regions.
    ids = list(tokenizer.encode(batch.answer))
    z = tokenizer.embed(batch.answer).float() if config.corrective_targets and corrupt else None
    total_regions = batch.answer.shape[1] // config.region_size
    kept = torch.minimum(batch.canvas_regions, batch.true_regions)
    more = batch.canvas_regions < batch.true_regions
    canvas = torch.zeros(*batch.answer.shape, config.canvas_dim, device=batch.answer.device)
    canvases, valid, labels = [], [], []
    for level, per_region in enumerate(config.schedule):
        region_of = torch.arange(total_regions * per_region, device=canvas.device) // per_region
        canvases.append(tokenizer.quantizer.down(level, canvas))
        if z is not None and level > 0:
            with torch.autocast(device_type=canvas.device.type, enabled=False):
                ids[level], _ = nearest(tokenizer.quantizer.down(level, z - canvas), tokenizer.quantizer.codebook(level))
        if level == 0:
            level_valid, level_labels = _level1_targets(ids[0], region_of, batch, more, config)
        else:
            # Fine levels only ever see canvases that fit: trimmed regions don't exist, and on
            # MORE examples the fine levels would never run at inference.
            level_valid = (region_of[None] < kept[:, None]) & ~more[:, None]
            level_labels = torch.where(level_valid, ids[level], IGNORE)
        valid.append(level_valid)
        labels.append(level_labels)
        if level < config.num_levels - 1:
            rate = config.corruption[level] if corrupt else 0.0
            fed = _corrupt(ids[level], rate, config.codebook_sizes[level], generator)
            # Through the level filter and in full precision, exactly as canvas_from_ids does at
            # inference. Plain copies here made training canvases differ from generation's.
            with torch.autocast(device_type=canvas.device.type, enabled=False):
                copies = tokenizer.quantizer.up(level, F.embedding(fed, tokenizer.quantizer.codebook(level)))
                canvas = canvas + tokenizer.quantizer.shape(level, copies)
    level0 = torch.where(batch.length_labeled, batch.true_regions - 1, IGNORE)
    return TeacherInputs(tuple(canvases), tuple(valid), tuple(labels), level0)


def teacher_forward(
    model: NCMGenerator,
    tokenizer: NCMTokenizer,
    batch: GeneratorBatch,
    corrupt: bool = True,
    generator: torch.Generator | None = None,
    attention: str = "sdpa",
) -> tuple[GeneratorOutput, TeacherInputs]:
    """All levels in one pass, plus level 0. `model` may be wrapped for multi-GPU training."""
    config = getattr(model, "module", model).config
    inputs = build_teacher_inputs(batch, tokenizer, config, corrupt, generator)
    blocks = [LevelBlock(level, c, v) for level, (c, v) in enumerate(zip(inputs.canvases, inputs.valid))]
    return model(batch.prompt, batch.prompt_len, blocks, with_level0=True, attention=attention), inputs


def _level1_targets(
    ids: Tensor, region_of: Tensor, batch: GeneratorBatch, more: Tensor, config: GeneratorConfig
) -> tuple[Tensor, Tensor]:
    valid = region_of[None] < batch.canvas_regions[:, None]
    labels = torch.where(region_of[None] >= batch.true_regions[:, None], config.blank_id, ids)
    last = torch.arange(len(region_of), device=ids.device)[None] == batch.canvas_regions[:, None] * config.schedule[0] - 1
    labels = torch.where(more[:, None] & last, config.more_id, labels)
    return valid, torch.where(valid, labels, IGNORE)


def _check_matching_layout(tokenizer: NCMTokenizer, config: GeneratorConfig) -> None:
    t = tokenizer.config
    ours = (config.canvas_dim, config.region_size, config.schedule, config.codebook_sizes, config.pad_id, config.interpolate)
    theirs = (t.dim, t.region_size, t.schedule, t.codebook_sizes, t.pad_id, t.interpolate)
    if ours != theirs:
        raise ValueError(f"generator canvas layout {ours} does not match the tokenizer's {theirs}")


def _corrupt(ids: Tensor, rate: float, size: int, generator: torch.Generator | None) -> Tensor:
    if rate <= 0:
        return ids
    swap = torch.rand(ids.shape, generator=generator, device=ids.device) < rate
    random = torch.randint(0, size, ids.shape, generator=generator, device=ids.device)
    return torch.where(swap, random, ids)
