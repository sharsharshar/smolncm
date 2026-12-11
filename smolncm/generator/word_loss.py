"""Placement-tolerant word loss (owner, 2026-12-11).

The code loss grades every slot on its own, so a right word one slot off counts as wrong as a
wrong word; `scripts/slot_errors.py` found that this is about half of what the slot-fixing
levels get wrong once the plan is right. Here the canvas a level would leave behind (the true
levels below it plus the model's probability-weighted pick at that level) is decoded to words by
the frozen tokenizer decoder, and the words are scored against the answer over every in-order
alignment that moves a word at most `band` slots, the idea of AXE (Ghazvininejad et al., 2020).
A slot or an answer word left unmatched costs `skip`, so a doubled word is still punished.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from smolncm.generator.config import GeneratorConfig
from smolncm.generator.loss import GeneratorLoss
from smolncm.generator.model import GeneratorOutput
from smolncm.generator.teacher import GeneratorBatch, TeacherInputs
from smolncm.tokenizer import NCMTokenizer

# Stands in for "no alignment reaches here"; finite so the soft minimum has no NaN gradients.
UNREACHABLE = -1e9


@dataclass(frozen=True)
class WordLoss:
    levels: tuple[Tensor | None, ...]  # per word-loss level: mean per answer token; None when nothing was graded
    extra: Tensor  # what to add to the generator loss's total


def aligned_nll(pair: Tensor, band: int, skip: float) -> Tensor:
    """pair[n, i, j] = log P_j(y_i): slot j's log-probability of answer word i. Returns (n,):
    minus the log of the summed score of all in-order alignments within `band` slots.

    State: i answer words and i + d slots used, d in [-band, band]. A step matches word i to
    slot j, or leaves a slot unmatched, or leaves a word unmatched (each of the last two costs
    `skip`). With band 0 only matching is left, which is the plain cross-entropy.
    """
    n, words, slots = pair.shape
    offsets = torch.arange(-band, band + 1, device=pair.device)
    state = torch.where(offsets >= 0, -skip * offsets.clamp(min=0).to(pair.dtype), UNREACHABLE).expand(n, -1)
    state = torch.where((offsets <= slots)[None], state, UNREACHABLE)
    unreachable = pair.new_full((n, 1), UNREACHABLE)
    # Everything that does not depend on the scores is laid out once: this loop runs for every
    # micro-batch and its many small steps, not the decoder pass, set the cost of the loss.
    used = torch.arange(1, words + 1, device=pair.device)[:, None] + offsets  # (words, offsets): slots used after word i
    banded = pair.gather(2, (used - 1).clamp(0, slots - 1)[None].expand(n, -1, -1))  # word i against slot i + d
    can_match, can_drop = (used >= 1) & (used <= slots), (used >= 0) & (used <= slots)
    ramp = skip * torch.arange(2 * band + 1, device=pair.device, dtype=pair.dtype)
    for i in range(words):
        match = torch.where(can_match[i], state + banded[:, i], UNREACHABLE)
        # Leaving word i unmatched keeps the slot count and comes from one offset up.
        drop_word = torch.where(can_drop[i], torch.cat([state[:, 1:], unreachable], dim=1) - skip, UNREACHABLE)
        base = torch.logaddexp(match, drop_word)
        # Leaving a slot unmatched moves one offset up within the same row: a running soft
        # maximum with `skip` charged per offset moved.
        scan = torch.logcumsumexp(base + ramp, dim=1) - ramp
        state = torch.where(can_match[i], scan, base)
    return -state[:, band]


def word_loss(
    output: GeneratorOutput,
    inputs: TeacherInputs,
    batch: GeneratorBatch,
    tokenizer: NCMTokenizer,
    config: GeneratorConfig,
    base: GeneratorLoss,
) -> WordLoss:
    """The word loss at config.word_loss_levels, and the amount it changes the total by: each
    level's word loss counts word_loss_weight of a level, and the code loss at that level drops
    to word_loss_code_weight of a level. The other levels keep the weight they had."""
    quantizer, region = tokenizer.quantizer, config.region_size
    ids = tokenizer.encode(batch.answer)
    rows, length = batch.answer.shape
    levels = []
    for level in config.word_loss_levels:
        valid = inputs.valid[level]
        graded = valid[:, :: config.schedule[level]]  # (B, regions): the level is graded by whole regions
        if not bool(graded.any()):
            levels.append(None)
            continue
        with torch.autocast(device_type=batch.answer.device.type, enabled=False):
            book = quantizer.codebook(level)
            probs = output.level_logits[level].float()[..., : book.shape[0]].softmax(dim=-1)
            # Regions the level is not graded on keep their true codes, so the decoder reads a
            # whole canvas and nothing flows back from them.
            codes = torch.where(valid[..., None], probs @ book, F.embedding(ids[level], book))
            canvas = quantizer.canvas_from_ids(ids[:level]) + quantizer.shape(level, quantizer.up(level, codes))
        log_probs = tokenizer.decoder(canvas).float().log_softmax(dim=-1)
        log_probs = log_probs.view(rows, length // region, region, -1)[graded]  # (N, region, vocab)
        answer = batch.answer.view(rows, length // region, region)[graded]  # (N, region)
        levels.append(log_probs.gather(2, answer[:, None, :].expand(-1, region, -1)).transpose(1, 2))
    # One alignment for all levels: its cost is in the number of steps, not in the rows.
    pairs = [pair for pair in levels if pair is not None]
    if pairs:
        costs = aligned_nll(torch.cat(pairs), config.word_loss_band, config.word_loss_skip).split([len(pair) for pair in pairs])
        costs = iter(cost.sum() / (len(cost) * region) for cost in costs)
        levels = [None if pair is None else next(costs) for pair in levels]
    parts = sum(level is not None for level in base.levels) + (base.level0 is not None)
    extra = base.total.new_zeros(())
    for level, words in zip(config.word_loss_levels, levels):
        if words is not None:
            extra = extra + config.word_loss_weight * words / parts
        if base.levels[level] is not None:
            extra = extra - (1.0 - config.word_loss_code_weight) * base.levels[level] / parts
    return WordLoss(levels=tuple(levels), extra=extra)
