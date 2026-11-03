import json
from dataclasses import asdict

import numpy as np
import torch

from conftest import padded_answers
from smolncm.data.pairs import PairBatch, PairWriter
from smolncm.generator.batching import CanvasMix, sample_canvas_regions, to_generator_batch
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


def test_pretraining_canvas_is_exact_and_sft_widens_the_answer():
    pairs = PairBatch(torch.zeros(4, 3, dtype=torch.long), torch.tensor([3, 1, 0, 2]), torch.ones(4, 16, dtype=torch.long), regions=2)
    rng = np.random.default_rng(1)
    pretrain = to_generator_batch(pairs, "pretrain", max_regions=4, pad_id=0, rng=rng)
    assert pretrain.canvas_regions.tolist() == [2, 2, 2, 2] and not pretrain.length_labeled.any()
    sft = to_generator_batch(pairs, "sft", max_regions=4, pad_id=0, rng=rng, mix=CanvasMix(0.0, 1.0, 0.0))
    assert (sft.canvas_regions > 2).all() and sft.length_labeled.all()
    assert sft.answer.shape[1] == int(sft.canvas_regions.max()) * 8
    assert (sft.answer[:, 16:] == 0).all(), "the extra regions are padding"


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
