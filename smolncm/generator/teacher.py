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
    # One entry per block. Without two-step levels there is one block per level, in order.
    block_levels: tuple[int, ...] = ()
    chosen: tuple[Tensor | None, ...] = ()  # LevelBlock.chosen for each block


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
    more = batch.canvas_regions < batch.true_regions
    # With pad_regions a too-big canvas keeps its spare regions; their targets are PAD codes.
    # (MORE rows are left out of the fine levels either way.)
    kept = batch.canvas_regions if config.pad_regions else torch.minimum(batch.canvas_regions, batch.true_regions)
    canvas = torch.zeros(*batch.answer.shape, config.canvas_dim, device=batch.answer.device)
    canvases, valid, labels, block_levels, chosen = [], [], [], [], []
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
        two_step = level in config.two_step_levels
        fed = None
        if level < config.num_levels - 1 or two_step:
            # The last level is fed only to its own second pass; it borrows the last rate.
            rate = config.corruption[min(level, config.num_levels - 2)] if corrupt else 0.0
            fed = _corrupt(ids[level], rate, config.codebook_sizes[level], generator)
        if two_step:
            if config.two_step_random:
                first = torch.rand(level_labels.shape, generator=generator, device=canvas.device) < 0.5
            else:
                first = (torch.arange(level_labels.shape[1], device=canvas.device) % 2 == 0)[None]
            # First pass: the canvas already appended, graded on the first half. Second pass: the
            # same canvas plus those positions' codes, graded on the rest.
            canvases.append(half_chosen_canvas(tokenizer, level, canvas, fed, first))
            valid += [level_valid, level_valid]
            labels += [torch.where(first, level_labels, IGNORE), torch.where(~first, level_labels, IGNORE)]
            first = first if config.two_step_random else first[0]
            block_levels += [level, level]
            chosen += [None, first]
        else:
            valid.append(level_valid)
            labels.append(level_labels)
            block_levels.append(level)
            chosen.append(None)
        if level < config.num_levels - 1:
            # Through the level filter and in full precision, exactly as canvas_from_ids does at
            # inference. Plain copies here made training canvases differ from generation's.
            with torch.autocast(device_type=canvas.device.type, enabled=False):
                copies = tokenizer.quantizer.up(level, F.embedding(fed, tokenizer.quantizer.codebook(level)))
                canvas = canvas + tokenizer.quantizer.shape(level, copies)
    level0 = torch.where(batch.length_labeled, batch.true_regions - 1, IGNORE)
    return TeacherInputs(tuple(canvases), tuple(valid), tuple(labels), level0, tuple(block_levels), tuple(chosen))


@torch.no_grad()
def half_chosen_canvas(tokenizer: NCMTokenizer, level: int, canvas: Tensor, ids: Tensor,
                       first: Tensor | None = None) -> Tensor:
    """Input for the second pass of a two-step level: `canvas` (B, L, d, everything before this
    level) plus this level's codes at the first-half positions (`first`, (n,) or (B, n) bool;
    default every other position), shrunk to the level's positions.

    Training and generation both build it here, so the second pass sees the same thing in both.
    """
    quantizer = tokenizer.quantizer
    if first is None:
        first = torch.arange(ids.shape[1], device=ids.device) % 2 == 0
    first = first if first.dim() == 2 else first[None]
    with torch.autocast(device_type=canvas.device.type, enabled=False):
        half = F.embedding(ids, quantizer.codebook(level)) * first[:, :, None]
        return quantizer.down(level, canvas.float() + quantizer.shape(level, quantizer.up(level, half)))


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
    blocks = [LevelBlock(*block) for block in zip(inputs.block_levels, inputs.canvases, inputs.valid, inputs.chosen)]
    return model(batch.prompt, batch.prompt_len, blocks, with_level0=True, attention=attention), inputs


def _level1_targets(
    ids: Tensor, region_of: Tensor, batch: GeneratorBatch, more: Tensor, config: GeneratorConfig
) -> tuple[Tensor, Tensor]:
    valid = region_of[None] < batch.canvas_regions[:, None]
    spare = region_of[None] >= batch.true_regions[:, None]
    # pad_regions: a spare region's target is its own code, the encoding of an all-PAD region.
    labels = ids if config.pad_regions else torch.where(spare, config.blank_id, ids)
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
