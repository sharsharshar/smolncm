import json
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from conftest import padded_answers
from smolncm.data.pairs import PairBatch, PairWriter
from smolncm.generator.batching import (CanvasMix, blend_offsets, empty_some_prompts, mix_offsets, sample_canvas_regions,
                                        to_generator_batch)
from smolncm.generator.train import GeneratorTrainConfig, load_generator, train_generator
from smolncm.tokenizer import NCMTokenizer

TINY = dict(dim=32, layers=2, heads=4, kv_heads=2, ffn_dim=64, corruption=(0.5, 0.4, 0.3))


def test_canvas_mix_matches_its_shares():
    rng = np.random.default_rng(0)
    true = np.full(20_000, 8)
    canvas = sample_canvas_regions(true, CanvasMix(), max_regions=16, rng=rng)
    shares = [(canvas == true).mean(), (canvas > true).mean(), (canvas < true).mean()]
    assert np.allclose(shares, [0.6, 0.25, 0.15], atol=0.015)
    assert canvas.max() <= 11 and canvas.min() >= 6  # at most 3 extra, 2 fewer


def test_offset_mix_follows_its_distribution_and_stays_in_range():
    rng = np.random.default_rng(0)
    true = np.full(20_000, 14)
    mix = CanvasMix(offsets=((-1, 0.25), (0, 0.25), (4, 0.5)))
    canvas = sample_canvas_regions(true, mix, max_regions=16, rng=rng)
    assert np.allclose([(canvas == 13).mean(), (canvas == 14).mean()], [0.25, 0.25], atol=0.015)
    assert (canvas == 16).mean() > 0.48, "14 + 4 is clipped to the 16 regions that exist"
    one = sample_canvas_regions(np.ones(100, dtype=int), mix, max_regions=16, rng=rng)
    assert one.min() == 1


def test_offset_mix_must_add_up_to_one():
    with pytest.raises(ValueError):
        CanvasMix(offsets=((0, 0.5), (1, 0.4)))


def test_blended_offsets_mix_the_measurement_with_the_shares_and_clip_the_tails():
    # The default mix as offsets: exact 0.6, +1..+3 at 0.25 / 3 each, -1..-2 at 0.15 / 2 each.
    base = mix_offsets(CanvasMix())
    assert base[0] == pytest.approx(0.6) and base[3] == pytest.approx(0.25 / 3) and base[-2] == pytest.approx(0.075)
    blended = dict(blend_offsets({0: 30, 6: 50, 11: 20}, CanvasMix(), weight=0.5, lowest=-4, highest=8))
    assert sum(blended.values()) == pytest.approx(1.0)
    assert blended[0] == pytest.approx(0.5 * 0.3 + 0.5 * 0.6)
    assert blended[8] == pytest.approx(0.5 * 0.2), "offsets past the highest land on it"
    assert blended[-1] == pytest.approx(0.5 * 0.075)


def test_pretraining_canvas_is_exact_and_sft_widens_the_answer():
    pairs = PairBatch(torch.zeros(4, 3, dtype=torch.long), torch.tensor([3, 1, 0, 2]), torch.ones(4, 16, dtype=torch.long), regions=2)
    rng = np.random.default_rng(1)
    pretrain = to_generator_batch(pairs, "pretrain", max_regions=4, pad_id=0, rng=rng)
    assert pretrain.canvas_regions.tolist() == [2, 2, 2, 2] and not pretrain.length_labeled.any()
    sft = to_generator_batch(pairs, "sft", max_regions=4, pad_id=0, rng=rng, mix=CanvasMix(0.0, 1.0, 0.0))
    assert (sft.canvas_regions > 2).all() and sft.length_labeled.all()
    assert sft.answer.shape[1] == int(sft.canvas_regions.max()) * 8
    assert (sft.answer[:, 16:] == 0).all(), "the extra regions are padding"


def test_emptying_some_prompts_hides_the_question_and_leaves_length_ungraded_there():
    pairs = PairBatch(torch.zeros(2000, 3, dtype=torch.long), torch.full((2000,), 3), torch.ones(2000, 16, dtype=torch.long), regions=2)
    batch = to_generator_batch(pairs, "sft", max_regions=4, pad_id=0, rng=np.random.default_rng(1))
    rng = np.random.default_rng(2)
    assert empty_some_prompts(batch, 0.0, rng) is batch
    assert rng.random() == np.random.default_rng(2).random(), "rate 0 draws nothing, so old runs resume exactly"
    emptied = empty_some_prompts(batch, 0.1, rng)
    gone = emptied.prompt_len == 0
    assert 0.07 < gone.float().mean() < 0.13
    assert (emptied.prompt_len[~gone] == 3).all() and emptied.length_labeled[~gone].all()
    assert not emptied.length_labeled[gone].any(), "the answer's length is only ever predicted with the question in view"
    assert torch.equal(emptied.answer, batch.answer) and batch.prompt_len.min() == 3, "the input batch is untouched"


def write_pairs(directory, seed, rows=40):
    rng = np.random.default_rng(seed)
    writer = PairWriter(region_size=8, max_regions=4)
    for _ in range(rows):
        regions = int(rng.integers(1, 5))
        canvas = rng.integers(1, 32, regions * 8)
        canvas[regions * 8 - int(rng.integers(0, 8)) :] = 0
        writer.add(rng.integers(1, 32, int(rng.integers(0, 10))), canvas)
    writer.save(directory)


def test_pretraining_then_sft_end_to_end(tiny_config, tmp_path):
    torch.manual_seed(0)
    tokenizer = NCMTokenizer(tiny_config).eval()
    tokenizer.init_codebooks(padded_answers(tiny_config, batch=16, regions=4, seed=0))
    tokenizer_path = tmp_path / "tokenizer.pt"
    torch.save({"model": tokenizer.state_dict(), "config": asdict(tiny_config)}, tokenizer_path)
    for split, seed in (("train", 1), ("val", 2)):
        write_pairs(tmp_path / "data" / split, seed)

    config = GeneratorTrainConfig(stage="pretrain", steps=4, tokens_per_batch=256, warmup_steps=1,
                                  log_every=2, eval_every=2, eval_tokens_per_batch=128)
    metrics = train_generator(config, tokenizer_path, tmp_path / "data", tmp_path / "pretrain", "cpu", model_overrides=TINY)
    assert metrics["level0_exact"] is None, "pretraining never grades level 0"
    assert all(loss is not None for loss in metrics["level_loss"])
    assert metrics["prompt_dependence"] is not None

    pretrained = tmp_path / "pretrain" / "generator.pt"
    sft_config = GeneratorTrainConfig(stage="sft", steps=3, tokens_per_batch=256, warmup_steps=1,
                                      log_every=1, eval_every=3, eval_tokens_per_batch=128)
    metrics = train_generator(sft_config, tokenizer_path, tmp_path / "data", tmp_path / "sft", "cpu", init_from=pretrained)
    assert metrics["level0_within_1"] is not None
    assert load_generator(tmp_path / "sft" / "generator.pt", "cpu").config.layers == 2
    records = [json.loads(line) for line in (tmp_path / "sft" / "log.jsonl").read_text().splitlines()]
    assert sum("eval" in r for r in records) == 1 and any(r.get("level0") is not None for r in records)
    # The norm before clipping, averaged since the last log line, and how often the clip bit.
    logged = [r for r in records if "loss" in r]
    assert all(r["grad_norm"] > 0 and 0.0 <= r["clipped"] <= 1.0 for r in logged)

    # Half the questions hidden: level 0 is still graded on the rest, and evaluation keeps every question.
    metrics = train_generator(replace(sft_config, empty_prompt_rate=0.5), tokenizer_path, tmp_path / "data",
                              tmp_path / "sft-empty", "cpu", init_from=pretrained)
    assert metrics["level0_within_1"] is not None and metrics["prompt_dependence"] is not None

    # The placement-tolerant word loss switched on for SFT from the same pretrained weights.
    words = dict(word_loss_levels=(1, 2), word_loss_code_weight=0.5)
    train_generator(sft_config, tokenizer_path, tmp_path / "data", tmp_path / "sft-words", "cpu",
                    init_from=pretrained, model_overrides=words)
    records = [json.loads(line) for line in (tmp_path / "sft-words" / "log.jsonl").read_text().splitlines()]
    logged = [r for r in records if "loss" in r]
    assert logged and all(len(r["word_loss"]) == 2 and all(w > 0 for w in r["word_loss"]) for r in logged)
    assert load_generator(tmp_path / "sft-words" / "generator.pt", "cpu").config.word_loss_levels == (1, 2)


def test_weight_averages_are_saved_next_to_the_last_weights_and_survive_a_restart(tiny_config, tmp_path):
    torch.manual_seed(0)
    tokenizer = NCMTokenizer(tiny_config).eval()
    tokenizer.init_codebooks(padded_answers(tiny_config, batch=16, regions=4, seed=0))
    tokenizer_path = tmp_path / "tokenizer.pt"
    torch.save({"model": tokenizer.state_dict(), "config": asdict(tiny_config)}, tokenizer_path)
    for split, seed in (("train", 1), ("val", 2)):
        write_pairs(tmp_path / "data" / split, seed)

    def run(out, **extra):
        config = GeneratorTrainConfig(stage="pretrain", steps=6, tokens_per_batch=256, warmup_steps=1, log_every=2,
                                      eval_every=6, eval_tokens_per_batch=128, checkpoint_every=1,
                                      ema_decays=(0.0, 0.9), **extra)
        train_generator(config, tokenizer_path, tmp_path / "data", tmp_path / out, "cpu", model_overrides=TINY)
        return {name: load_generator(tmp_path / out / f"{name}.pt", "cpu").state_dict()
                for name in ("generator", "generator-ema0", "generator-ema0.9")}

    straight = run("straight")
    same = lambda a, b: all(torch.equal(a[k], b[k]) for k in a)  # noqa: E731
    # Decay 0 keeps only the newest weights; 0.9 still carries the earlier steps.
    assert same(straight["generator"], straight["generator-ema0"])
    assert not same(straight["generator"], straight["generator-ema0.9"])
    # Stopped after a step and started again, the averages come out the same as in one go.
    run("stopped", deadline=0.0)
    restarted = run("stopped")
    assert same(straight["generator-ema0.9"], restarted["generator-ema0.9"])


def test_noise_summary_separates_the_shared_gradient_from_the_batch_noise():
    from smolncm.generator.grad_noise import noise_summary

    # 64 "batch gradients": one shared direction of length 3 plus independent noise of length 4.
    rng = np.random.default_rng(0)
    dim = 20_000
    mu = np.zeros(dim)
    mu[0] = 3.0
    grads = mu + rng.normal(0.0, 4.0 / np.sqrt(dim), size=(64, dim))
    summary = noise_summary([float((g**2).sum()) for g in grads], float((grads.mean(0) ** 2).sum()))
    assert summary["batches"] == 64
    assert summary["signal_norm"] == pytest.approx(3.0, rel=0.1)
    assert summary["noise_norm"] == pytest.approx(4.0, rel=0.05)
    assert summary["noise_to_signal"] == pytest.approx(16 / 9, rel=0.2)
    assert summary["batch_grad_norm"] == pytest.approx(5.0, rel=0.05)


def test_gradient_noise_runs_on_a_tiny_generator(tiny_config):
    from smolncm.generator import GeneratorConfig, NCMGenerator
    from smolncm.generator.grad_noise import gradient_noise

    torch.manual_seed(0)
    tokenizer = NCMTokenizer(tiny_config).eval()
    tokenizer.init_codebooks(padded_answers(tiny_config, batch=16, regions=4, seed=0))
    model = NCMGenerator(GeneratorConfig.for_tokenizer(tiny_config, **TINY))
    rng = np.random.default_rng(0)
    def pairs():
        return PairBatch(torch.from_numpy(rng.integers(1, 32, (4, 3))), torch.tensor([3, 1, 0, 2]),
                         torch.from_numpy(rng.integers(1, 32, (4, 16))), regions=2)

    batches = [to_generator_batch(pairs(), "pretrain", tiny_config.max_regions, tiny_config.pad_id, rng) for _ in range(6)]
    summary = gradient_noise(model, tokenizer, batches)
    assert summary["batches"] == 6 and summary["batch_grad_norm"] > 0
    assert 0 < summary["mean_grad_norm"] <= summary["batch_grad_norm"] * 1.001
    assert all(p.grad is None for p in model.parameters()), "it leaves no gradients behind"
