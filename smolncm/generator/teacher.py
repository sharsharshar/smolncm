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
    sketch_model: NCMGenerator | None = None,
) -> TeacherInputs:
    """sketch_model: with a trim level, the model whose own sketch fills a share of the spare
    regions (trim_sketch_share); without it every filled spare region takes another answer's codes.
    With rollout it is the model whose own picks the fine levels are fed."""
    _check_matching_layout(tokenizer, config)
    # The tokenizer is region-local, so encoding the PAD-only regions past an answer's end
    # cannot change the codes of its real regions.
    ids = list(tokenizer.encode(batch.answer))
    trim = config.trim_level
    # What the canvas is built from: the true codes, except a trim model's spare regions before
    # the trim level, which hold what generation would have put there.
    fed_ids = list(ids)
    if trim is not None:
        fed_ids[:trim] = spare_codes(ids, batch, config, generator, sketch_model, tokenizer)
    rollout = config.rollout != "off" and corrupt
    if rollout and sketch_model is None:
        raise ValueError("rollout training needs the model that makes the picks")
    repair = config.corrective_targets or (rollout and config.rollout_repair)
    z = tokenizer.embed(batch.answer).float() if repair and corrupt else None
    # Rollout levels before this one see no picks, so their true codes still fit their canvas.
    repair_after = config.rollout_from if rollout else 0
    cache = sketch_model.encode_prompt(batch.prompt, batch.prompt_len) if rollout else None
    total_regions = batch.answer.shape[1] // config.region_size
    more = batch.canvas_regions < batch.true_regions
    # With pad_regions a too-big canvas keeps its spare regions; their targets are PAD codes.
    # (MORE rows are left out of the fine levels either way.)
    kept = batch.canvas_regions if config.pad_regions else torch.minimum(batch.canvas_regions, batch.true_regions)
    canvas = torch.zeros(*batch.answer.shape, config.canvas_dim, device=batch.answer.device)
    # rollout "pass" makes its picks from this one: the same plan, the true codes after it.
    true_canvas = canvas if rollout and config.rollout == "pass" else None
    example_rate = None
    if config.corruption_random and corrupt:
        example_rate = torch.rand(batch.answer.shape[0], 1, generator=generator, device=batch.answer.device)
    canvases, valid, labels, block_levels, chosen = [], [], [], [], []
    for level, per_region in enumerate(config.schedule):
        region_of = torch.arange(total_regions * per_region, device=canvas.device) // per_region
        canvases.append(tokenizer.quantizer.down(level, canvas))
        if z is not None and level > repair_after:
            with torch.autocast(device_type=canvas.device.type, enabled=False):
                ids[level], _ = nearest(tokenizer.quantizer.down(level, z - canvas), tokenizer.quantizer.codebook(level))
        if level == 0:
            level_valid, level_labels = _level1_targets(ids[0], region_of, batch, more, config)
        else:
            # Fine levels only ever see canvases that fit: trimmed regions don't exist, and on
            # MORE examples the fine levels would never run at inference.
            reach = batch.canvas_regions if trim is not None and level <= trim else kept
            level_valid = (region_of[None] < reach[:, None]) & ~more[:, None]
            level_labels = torch.where(level_valid, ids[level], IGNORE)
            if trim is not None and level <= trim:
                # Spare regions up to the trim level: never graded on their filler; at the trim
                # level each one's first position learns BLANK.
                spare = level_valid & (region_of[None] >= batch.true_regions[:, None])
                level_labels = torch.where(spare, IGNORE, level_labels)
                if level == trim:
                    first = (torch.arange(len(region_of), device=canvas.device) % per_region == 0)[None]
                    level_labels = torch.where(spare & first, config.trim_blank_id, level_labels)
        two_step = level in config.two_step_levels
        fed = None
        if level < config.num_levels - 1 or two_step:
            # The last level is fed only to its own second pass; it borrows the last rate.
            rate = config.corruption[min(level, config.num_levels - 2)] if corrupt else 0.0
            if example_rate is not None:
                rate = example_rate if level > 0 else 0.0
            if rollout and level >= config.rollout_from:
                shown = canvases[-1] if true_canvas is None else tokenizer.quantizer.down(level, true_canvas)
                fed = torch.where(level_valid, _own_picks(sketch_model, cache, level, shown, level_valid, config), fed_ids[level])
            else:
                fed = _corrupt(fed_ids[level], rate, config.codebook_sizes[level], generator)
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
                if true_canvas is not None:
                    kept_true = copies if level < config.rollout_from else tokenizer.quantizer.up(
                        level, F.embedding(fed_ids[level], tokenizer.quantizer.codebook(level)))
                    true_canvas = true_canvas + tokenizer.quantizer.shape(level, kept_true)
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
    inner = getattr(model, "module", model)
    inputs = build_teacher_inputs(batch, tokenizer, inner.config, corrupt, generator, sketch_model=inner)
    blocks = [LevelBlock(*block) for block in zip(inputs.block_levels, inputs.canvases, inputs.valid, inputs.chosen)]
    return model(batch.prompt, batch.prompt_len, blocks, with_level0=True, attention=attention), inputs


@torch.no_grad()
def spare_codes(
    ids: list[Tensor],
    batch: GeneratorBatch,
    config: GeneratorConfig,
    generator: torch.Generator | None = None,
    model: NCMGenerator | None = None,
    tokenizer: NCMTokenizer | None = None,
) -> list[Tensor]:
    """Codes of the levels before the trim level, with every too-big canvas's spare regions
    filled the way generation fills them: level 1 rarely blanks them all, so they reach the trim
    level holding text that looks real. Each such row takes the next row's answer, read from its
    start again whenever it runs out, or (trim_sketch_share of rows, given a model) the model's
    own sketch of those regions, sampled as generation samples them."""
    true, size = batch.true_regions, batch.canvas_regions
    too_big = size > true
    donor = torch.roll(torch.arange(len(true), device=true.device), 1)
    total = batch.answer.shape[1] // config.region_size
    filled, spares = [], []
    for level in range(config.trim_level):
        per = config.schedule[level]
        position = torch.arange(total * per, device=true.device)
        region_of, slot = position // per, position % per
        spare = too_big[:, None] & (region_of[None] >= true[:, None]) & (region_of[None] < size[:, None])
        source = (region_of[None] % true[donor][:, None]) * per + slot[None]
        filled.append(torch.where(spare, ids[level][donor].gather(1, source), ids[level]))
        spares.append(spare)
    if model is None or config.trim_sketch_share <= 0 or not bool(too_big.any()):
        return filled
    drawn = torch.rand(len(true), generator=generator, device=true.device) < config.trim_sketch_share
    rows = (too_big & drawn).nonzero()[:, 0]
    if len(rows):
        _sketch_spare(model, tokenizer, batch, filled, spares, rows, config, generator)
    return filled


def _sketch_spare(model, tokenizer, batch, filled, spares, rows, config, generator) -> None:
    """Writes the model's own picks into `filled`'s spare regions for `rows`, level by level, on a
    canvas holding the true codes everywhere else."""
    from smolncm.generator.generate import default_temperatures  # generate imports this module

    quantizer = tokenizer.quantizer
    cache = model.encode_prompt(batch.prompt[rows], batch.prompt_len[rows])
    temperatures = default_temperatures(config.num_levels)
    canvas = torch.zeros(len(rows), batch.answer.shape[1], config.canvas_dim, device=batch.answer.device)
    for level in range(config.trim_level):
        per = config.schedule[level]
        valid = (torch.arange(filled[level].shape[1], device=canvas.device) // per)[None] < batch.canvas_regions[rows][:, None]
        block = LevelBlock(level, quantizer.down(level, canvas), valid)
        # Codes only: a region that reaches the trim level is one level 1 did not blank.
        logits = model(None, None, [block], with_level0=False, cache=cache).level_logits[0][..., : config.codebook_sizes[level]]
        if temperatures[level] <= 0:
            picked = logits.argmax(dim=-1)
        else:
            probs = (logits.float() / temperatures[level]).softmax(dim=-1)
            picked = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1, generator=generator).view(probs.shape[:2])
        codes = torch.where(spares[level][rows], picked, filled[level][rows])
        filled[level] = filled[level].index_put((rows,), codes)
        with torch.autocast(device_type=canvas.device.type, enabled=False):
            copies = quantizer.up(level, F.embedding(codes, quantizer.codebook(level)))
            canvas = canvas + quantizer.shape(level, copies)


def _own_picks(model, cache, level: int, canvas: Tensor, valid: Tensor, config: GeneratorConfig) -> Tensor:
    """The codes generation would pick at this level from this canvas. Greedy: the levels rollout
    covers are picked, not sampled, at inference (default_temperatures)."""
    block = LevelBlock(level, canvas, valid)
    logits = model(None, None, [block], with_level0=False, cache=cache).level_logits[0]
    return logits[..., : config.codebook_sizes[level]].argmax(dim=-1)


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


def _corrupt(ids: Tensor, rate: float | Tensor, size: int, generator: torch.Generator | None) -> Tensor:
    """rate: one share for the whole batch, or (B, 1) with a share per example."""
    if not torch.is_tensor(rate) and rate <= 0:
        return ids
    swap = torch.rand(ids.shape, generator=generator, device=ids.device) < rate
    random = torch.randint(0, size, ids.shape, generator=generator, device=ids.device)
    return torch.where(swap, random, ids)
