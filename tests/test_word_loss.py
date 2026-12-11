import math

import numpy as np
import pytest
import torch

from conftest import padded_answers
from smolncm.data.pairs import PairBatch
from smolncm.generator import GeneratorConfig, NCMGenerator
from smolncm.generator.batching import to_generator_batch
from smolncm.generator.loss import generator_loss
from smolncm.generator.teacher import teacher_forward
from smolncm.generator.word_loss import aligned_nll, word_loss
from smolncm.tokenizer import NCMTokenizer

TINY = dict(dim=32, layers=2, heads=4, kv_heads=2, ffn_dim=64, corruption=(0.5, 0.4, 0.3))


def pair_scores(predicted: list[int], targets: list[int], vocab: int = 20, wrong: float = 1e-4) -> torch.Tensor:
    """pair[0, i, j] = log P_j(targets[i]) when slot j puts almost all its mass on predicted[j]."""
    probs = torch.full((len(predicted), vocab), wrong)
    probs[torch.arange(len(predicted)), torch.tensor(predicted)] = 1.0 - wrong * (vocab - 1)
    return probs.log()[:, torch.tensor(targets)].T[None]


def test_band_zero_is_plain_cross_entropy():
    torch.manual_seed(0)
    pair = torch.randn(3, 8, 8).log_softmax(-1)
    plain = -pair.diagonal(dim1=1, dim2=2).sum(-1)
    assert torch.allclose(aligned_nll(pair, band=0, skip=3.0), plain, atol=1e-5)


def test_a_one_slot_shift_costs_two_skips_not_a_miss_per_word():
    targets = [3, 4, 5, 6, 7, 8, 9, 10]
    shifted = [11] + targets[:-1]  # every word one slot late, the last one pushed out
    pair = pair_scores(shifted, targets)
    in_place = float(aligned_nll(pair, band=0, skip=3.0))
    tolerant = float(aligned_nll(pair, band=2, skip=3.0))
    assert in_place > 8 * 5  # every slot holds the wrong word
    assert tolerant == pytest.approx(2 * 3.0, abs=0.1)


def test_a_doubled_word_is_still_punished():
    targets = [3, 4, 5, 6, 7, 8, 9, 10]
    exact = float(aligned_nll(pair_scores(targets, targets), band=2, skip=3.0))
    doubled = float(aligned_nll(pair_scores([3, 4, 4, 5, 6, 7, 8, 9], targets), band=2, skip=3.0))
    assert abs(exact) < 0.05
    # Two skips, and two ways to place them (either copy of the doubled word can be the spare one).
    assert doubled == pytest.approx(2 * 3.0 - math.log(2), abs=0.1)


def test_word_loss_reaches_the_generator_and_only_the_chosen_levels(tiny_config):
    torch.manual_seed(0)
    tokenizer = NCMTokenizer(tiny_config).eval().requires_grad_(False)
    tokenizer.init_codebooks(padded_answers(tiny_config, batch=16, regions=4, seed=0))
    config = GeneratorConfig.for_tokenizer(tiny_config, **TINY, word_loss_levels=(1, 2))
    model = NCMGenerator(config)
    rng = np.random.default_rng(0)
    pairs = PairBatch(torch.from_numpy(rng.integers(1, 32, (4, 3))), torch.tensor([3, 1, 0, 2]),
                      torch.from_numpy(rng.integers(1, 32, (4, 16))), regions=2)
    batch = to_generator_batch(pairs, "pretrain", tiny_config.max_regions, tiny_config.pad_id, rng)
    output, inputs = teacher_forward(model, tokenizer, batch, corrupt=True)
    base = generator_loss(output, inputs)
    words = word_loss(output, inputs, batch, tokenizer, config, base)
    assert len(words.levels) == 2 and all(math.isfinite(w.item()) and w.item() > 0 for w in words.levels)
    words.extra.backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in model.parameters())
    assert all(p.grad is None for p in tokenizer.parameters()), "the tokenizer stays frozen"


def test_word_loss_code_weight_takes_the_code_loss_down_at_those_levels(tiny_config):
    torch.manual_seed(0)
    tokenizer = NCMTokenizer(tiny_config).eval().requires_grad_(False)
    tokenizer.init_codebooks(padded_answers(tiny_config, batch=16, regions=4, seed=0))
    rng = np.random.default_rng(0)
    pairs = PairBatch(torch.from_numpy(rng.integers(1, 32, (4, 3))), torch.tensor([3, 1, 0, 2]),
                      torch.from_numpy(rng.integers(1, 32, (4, 16))), regions=2)
    batch = to_generator_batch(pairs, "pretrain", tiny_config.max_regions, tiny_config.pad_id, rng)
    kwargs = dict(word_loss_levels=(2,), word_loss_weight=0.0)
    full = GeneratorConfig.for_tokenizer(tiny_config, **TINY, **kwargs)
    half = GeneratorConfig.for_tokenizer(tiny_config, **TINY, **kwargs, word_loss_code_weight=0.5)
    model = NCMGenerator(full)
    output, inputs = teacher_forward(model, tokenizer, batch, corrupt=False)
    base = generator_loss(output, inputs)
    parts = sum(level is not None for level in base.levels) + (base.level0 is not None)
    assert word_loss(output, inputs, batch, tokenizer, full, base).extra.item() == pytest.approx(0.0, abs=1e-6)
    expected = -0.5 * float(base.levels[2]) / parts
    assert word_loss(output, inputs, batch, tokenizer, half, base).extra.item() == pytest.approx(expected, rel=1e-4)


def test_word_loss_config_is_checked(tiny_config):
    with pytest.raises(ValueError):
        GeneratorConfig.for_tokenizer(tiny_config, **TINY, word_loss_levels=(0,))
    with pytest.raises(ValueError):
        GeneratorConfig.for_tokenizer(tiny_config, **TINY, word_loss_levels=(1,), loss_weighting="code")
