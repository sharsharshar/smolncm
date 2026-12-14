import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from conftest import padded_answers
from smolncm.data.pairs import PairDataset, PairWriter
from smolncm.tokenizer import NCMTokenizer
from smolncm.tokenizer.checkpoint import load_tokenizer
from smolncm.tokenizer.prior import CodePrior, PriorConfig, rate_terms, soft_logits
from smolncm.tokenizer.train import TrainConfig
from smolncm.tokenizer.train_rate import RateConfig, train_rate

PRIOR = PriorConfig(prefix_dim=16, dim=32, heads=4, max_prefix=6, memory=3)


def _config(tiny_config):
    return replace(tiny_config, prequant_norm=True, tie_output=False, level_filter=True, ema_decay=0.95,
                   encoder_layers=2)


def _setup(tiny_config, batch=16, regions=2):
    config = _config(tiny_config)
    torch.manual_seed(0)
    tokenizer = NCMTokenizer(config)
    tokens = padded_answers(config, batch=batch, regions=regions, seed=1)
    tokenizer.init_codebooks(tokens)
    prior = CodePrior(config, PRIOR, torch.randn(config.vocab_size, PRIOR.prefix_dim))
    generator = torch.Generator().manual_seed(5)
    prompt = torch.randint(1, config.vocab_size, (batch, 9), generator=generator)
    prompt_len = torch.tensor(([9, 4, 0, 7, 9, 2] * batch)[:batch])
    prompt = torch.where(torch.arange(9)[None] < prompt_len[:, None], prompt, torch.zeros_like(prompt))
    return config, tokenizer, prior, tokens, prompt, prompt_len


def test_soft_assignment_peaks_on_the_hard_code(tiny_config):
    config, tokenizer, prior, tokens, _, _ = _setup(tiny_config)
    tokenizer.eval()
    out = tokenizer(tokens)
    for level, logits in enumerate(soft_logits(tokenizer.quantizer, out.z, out.encoding, prior.temperature)):
        assert logits.shape == (*out.ids[level].shape, config.codebook_sizes[level])
        assert torch.equal(logits.argmax(dim=-1), out.ids[level]), f"level {level + 1}"


def test_prior_reads_the_prompt_and_only_the_levels_below(tiny_config):
    config, tokenizer, prior, tokens, prompt, prompt_len = _setup(tiny_config)
    tokenizer.eval(), prior.eval()
    out = tokenizer(tokens)
    logits = prior(prompt, prompt_len, out.encoding.contributions, tokenizer.quantizer)
    assert [l.shape for l in logits] == [(*ids.shape, size) for ids, size in zip(out.ids, config.codebook_sizes)]
    # The row with an empty prompt still gets finite scores.
    assert all(torch.isfinite(l).all() for l in logits)

    # A batch whose prompts are all empty arrives with a zero-width prompt tensor.
    none = prior(prompt[:, :0], torch.zeros_like(prompt_len), out.encoding.contributions, tokenizer.quantizer)
    assert all(torch.isfinite(l).all() for l in none)
    assert torch.allclose(none[0][2], logits[0][2], atol=1e-5), "row 2's prompt was empty already"

    other = prompt.clone()
    other[0, 8] = (other[0, 8] % (config.vocab_size - 1)) + 1  # inside row 0's last 6 prompt tokens
    changed = prior(other, prompt_len, out.encoding.contributions, tokenizer.quantizer)
    assert not torch.allclose(changed[0][0], logits[0][0], atol=1e-6)
    assert torch.allclose(changed[0][1:], logits[0][1:], atol=1e-6)  # other rows have other prompts
    # Row 0's prompt has 9 tokens: the encoder reads the last 6 (3 to 8) and hands on its last 3 states.
    def with_token_changed(position):
        edited = prompt.clone()
        edited[0, position] = (edited[0, position] % (config.vocab_size - 1)) + 1
        return prior(edited, prompt_len, out.encoding.contributions, tokenizer.quantizer)[0][0]

    assert not torch.allclose(with_token_changed(3), logits[0][0], atol=1e-6), "read by the encoder, outside the memory"
    assert torch.allclose(with_token_changed(2), logits[0][0], atol=1e-6), "before the encoder's window"

    # Change what level 3 added to the canvas: levels 1 to 3 must score the same, level 4 differently.
    parts = list(out.encoding.contributions)
    parts[2] = parts[2] + 1.0
    moved = prior(prompt, prompt_len, parts, tokenizer.quantizer)
    for level in range(3):
        assert torch.allclose(moved[level], logits[level], atol=1e-5), f"level {level + 1} saw its own or a later level"
    assert not torch.allclose(moved[3], logits[3], atol=1e-5)


def test_prior_loss_trains_the_prior_and_rate_trains_the_encoder(tiny_config):
    config, tokenizer, prior, tokens, prompt, prompt_len = _setup(tiny_config)
    tokenizer.train(), prior.train()
    out = tokenizer(tokens)
    terms = rate_terms(tokenizer, prior, out, tokens, prompt, prompt_len, with_grad=True)
    assert terms.hard_nats.shape == (config.num_levels,) and float(terms.prior_loss) > 0 and float(terms.rate) > 0
    assert 0 < float(terms.hard_mass.min()) and float(terms.hard_mass.max()) <= 1

    terms.prior_loss.backward(retain_graph=True)
    assert all(p.grad is None for p in tokenizer.parameters()), "the prior's loss must not move the tokenizer"
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in prior.parameters())
    prior.zero_grad()

    terms.rate.backward()
    encoder = [p.grad for name, p in tokenizer.named_parameters() if name.startswith("encoder")]
    assert encoder and all(g is not None and g.abs().sum() > 0 for g in encoder)
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in prior.parameters()), "the rate term must not move the prior"
    assert all(p.grad is None for name, p in tokenizer.named_parameters() if name.startswith("decoder"))


def test_temperature_moves_the_hard_mass_toward_its_target(tiny_config):
    config, tokenizer, prior, tokens, prompt, prompt_len = _setup(tiny_config)
    tokenizer.train(), prior.train()
    out = tokenizer(tokens)
    first = rate_terms(tokenizer, prior, out, tokens, prompt, prompt_len, with_grad=False).hard_mass
    for _ in range(400):
        last = rate_terms(tokenizer, prior, out, tokens, prompt, prompt_len, with_grad=False).hard_mass
    assert float((last - PRIOR.target_mass).abs().max()) < float((first - PRIOR.target_mass).abs().max())
    assert float((last - PRIOR.target_mass).abs().max()) < 0.1


def _write_pairs(config, directory):
    for split, seed in (("train", 1), ("val", 2)):
        writer = PairWriter(config.region_size, config.max_regions)
        rng = np.random.default_rng(seed)
        for regions in range(1, config.max_regions + 1):
            for row in padded_answers(config, batch=40, regions=regions, seed=seed * 10 + regions):
                prompt = rng.integers(1, config.vocab_size, size=int(rng.integers(0, 12)))
                writer.add(prompt.astype(np.uint16), row.numpy().astype(np.uint16))
        writer.save(directory / split)


def test_canvas_budget_batches_ignore_prompt_length(tiny_config, tmp_path):
    _write_pairs(tiny_config, tmp_path)
    data = PairDataset(tmp_path / "train")
    rng = np.random.default_rng(0)
    for _ in range(20):
        batch = data.sample_canvas(128, tiny_config.pad_id, rng)
        assert batch.canvas.numel() == 128 - 128 % batch.canvas.shape[1]
        assert batch.prompt.shape[0] == batch.canvas.shape[0] == batch.prompt_len.shape[0]


@pytest.mark.parametrize("weight", [0.0, 0.5])
def test_train_rate_end_to_end(tiny_config, tmp_path, weight):
    config = _config(tiny_config)
    _write_pairs(config, tmp_path / "data")
    torch.save(torch.randn(config.vocab_size, PRIOR.prefix_dim), tmp_path / "emb.pt")
    train_config = TrainConfig(steps=8, tokens_per_batch=256, warmup_steps=2, log_every=2, eval_every=4,
                               eval_tokens_per_batch=128, init_sequences=40)
    rate = RateConfig(weight=weight, start_step=2, full_step=4, batch_share=0.5)
    metrics = train_rate(config, PRIOR, train_config, rate, tmp_path / "data", tmp_path / "emb.pt", tmp_path / "out", "cpu")

    assert load_tokenizer(tmp_path / "out" / "tokenizer.pt", "cpu").config == config
    assert (tmp_path / "out" / "prior.pt").exists()
    records = [json.loads(line) for line in (tmp_path / "out" / "log.jsonl").read_text().splitlines()]
    steps = [r for r in records if "loss" in r]
    assert steps[0]["rate_weight"] == 0.0 and steps[-1]["rate_weight"] == weight
    evals = [r["eval"] for r in records if "eval" in r]
    assert len(evals) == 2 and evals[-1] == metrics
    held = metrics["prior"]
    assert len(held["hard_nats"]) == config.num_levels and all(n > 0 for n in held["hard_nats"])
    assert held["hard_nats_total"] == pytest.approx(sum(held["hard_nats"]))
    assert held["soft_rate"] > 0 and len(held["hard_mass"]) == config.num_levels


def test_train_rate_stops_when_reconstruction_collapses(tiny_config, tmp_path):
    config = _config(tiny_config)
    _write_pairs(config, tmp_path / "data")
    torch.save(torch.randn(config.vocab_size, PRIOR.prefix_dim), tmp_path / "emb.pt")
    train_config = TrainConfig(steps=12, tokens_per_batch=256, warmup_steps=2, log_every=2, eval_every=2,
                               eval_tokens_per_batch=128, init_sequences=40)
    # A drop allowance below zero means any later evaluation counts as a collapse.
    rate = RateConfig(weight=0.5, start_step=2, full_step=4, batch_share=0.5, kill_accuracy_drop=-1.0)
    train_rate(config, PRIOR, train_config, rate, tmp_path / "data", tmp_path / "emb.pt", tmp_path / "out", "cpu")
    records = [json.loads(line) for line in (tmp_path / "out" / "log.jsonl").read_text().splitlines()]
    assert records[-1]["step"] == 4 and "killed" in records[-1]
    assert (tmp_path / "out" / ".killed").exists() and (tmp_path / "out" / "tokenizer.pt").exists()
