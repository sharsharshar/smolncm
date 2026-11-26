"""Exact resume after a deadline stop, the STOP file, gradient accumulation, and real 2-process
data-parallel runs."""

import json
import os
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import padded_answers
from smolncm.ar.train import ARTrainConfig, train_ar
from smolncm.data.pairs import PairWriter
from smolncm.data.prepare_ar import DocumentPlan, save_tokens
from smolncm.distributed import STOP_FILE
from smolncm.generator.train import GeneratorTrainConfig, train_generator
from smolncm.tokenizer import NCMTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from ddp_entry import AR_TINY, GENERATOR_TINY  # noqa: E402


def make_data(tiny_config, root: Path) -> None:
    torch.manual_seed(0)
    tokenizer = NCMTokenizer(tiny_config).eval()
    tokenizer.init_codebooks(padded_answers(tiny_config, batch=16, regions=4, seed=0))
    torch.save({"model": tokenizer.state_dict(), "config": asdict(tiny_config)}, root / "tokenizer.pt")
    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        writer = PairWriter(region_size=8, max_regions=4)
        for _ in range(40):
            regions = int(rng.integers(1, 5))
            writer.add(rng.integers(1, 32, int(rng.integers(0, 10))), rng.integers(1, 32, regions * 8))
        writer.save(root / "pairs" / split)
        save_tokens(rng.integers(3, 32, 600).astype(np.uint16), root / "ar" / split / "p", DocumentPlan("p", ("f",), 1))


def weights(path: Path) -> dict:
    return torch.load(path, weights_only=False)["model"]


def same_weights(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def generator_config(**changes) -> GeneratorTrainConfig:
    base = GeneratorTrainConfig(stage="pretrain", steps=20, tokens_per_batch=256, warmup_steps=2, log_every=5,
                                eval_every=20, checkpoint_every=5, eval_tokens_per_batch=128)
    return replace(base, **changes)


def test_generator_resumes_exactly_after_a_deadline_stop(tiny_config, tmp_path):
    make_data(tiny_config, tmp_path)
    args = (tmp_path / "tokenizer.pt", tmp_path / "pairs")
    train_generator(generator_config(), *args, tmp_path / "straight", "cpu", model_overrides=GENERATOR_TINY)

    train_generator(generator_config(deadline=0.0), *args, tmp_path / "interrupted", "cpu", model_overrides=GENERATOR_TINY)
    stopped = torch.load(tmp_path / "interrupted" / "last.pt", weights_only=False)
    assert stopped["step"] == 10, "the deadline is checked every 10 steps"
    records = [json.loads(line) for line in (tmp_path / "interrupted" / "log.jsonl").read_text().splitlines()]
    assert any(r.get("stopped_early") for r in records), "a deadline stop still evaluates"

    train_generator(generator_config(), *args, tmp_path / "interrupted", "cpu", model_overrides=GENERATOR_TINY)
    assert torch.load(tmp_path / "interrupted" / "last.pt", weights_only=False)["step"] == 20
    assert same_weights(weights(tmp_path / "straight" / "last.pt"), weights(tmp_path / "interrupted" / "last.pt"))


def test_ar_resumes_exactly_and_honours_the_stop_file(tiny_config, tmp_path):
    make_data(tiny_config, tmp_path)
    config = ARTrainConfig(stage="pretrain", steps=20, tokens_per_batch=64, seq_len=16, warmup_steps=2, log_every=5,
                           eval_every=20, checkpoint_every=5, eval_tokens_per_batch=32, eval_batches=1)
    train_ar(config, tmp_path / "ar", tmp_path / "straight", "cpu", config_overrides=AR_TINY)

    (tmp_path / "interrupted").mkdir()
    (tmp_path / "interrupted" / STOP_FILE).touch()
    train_ar(config, tmp_path / "ar", tmp_path / "interrupted", "cpu", config_overrides=AR_TINY)
    assert torch.load(tmp_path / "interrupted" / "last.pt", weights_only=False)["step"] == 10
    (tmp_path / "interrupted" / STOP_FILE).unlink()
    train_ar(config, tmp_path / "ar", tmp_path / "interrupted", "cpu", config_overrides=AR_TINY)
    assert same_weights(weights(tmp_path / "straight" / "last.pt"), weights(tmp_path / "interrupted" / "last.pt"))


def replay_same_draw(monkeypatch, sampler_class) -> None:
    """Every draw returns the rows a fixed rng picks, so N micro-batches are one batch N times."""
    sample = sampler_class.sample
    monkeypatch.setattr(sampler_class, "sample", lambda self, *args: sample(self, *args[:-1], np.random.default_rng(0)))


def record_clipped_grads(monkeypatch) -> list:
    """The gradients clipping receives, one entry per optimizer step (recorded before clipping)."""
    seen, clip = [], torch.nn.utils.clip_grad_norm_

    def recording(params, *args, **kwargs):
        params = list(params)
        seen.append([None if p.grad is None else p.grad.clone() for p in params])
        return clip(params, *args, **kwargs)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", recording)
    return seen


def close(a: list, b: list) -> bool:
    return len(a) == len(b) and all((x is None and y is None) or torch.allclose(x, y, atol=1e-6) for x, y in zip(a, b))


def close_weights(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.allclose(a[k], b[k], atol=1e-6) for k in a)


def test_generator_accumulating_one_batch_twice_matches_one_step(tiny_config, tmp_path, monkeypatch):
    import smolncm.generator.train as generator_train
    from smolncm.data.pairs import PairDataset

    make_data(tiny_config, tmp_path)
    replay_same_draw(monkeypatch, PairDataset)
    forward, forwards = generator_train.teacher_forward, []

    def same_corruption(*args, **kwargs):
        # The canvas corruption draws from torch's global rng; reseed so both micro-batches match.
        forwards.append(1)
        torch.manual_seed(0)
        return forward(*args, **kwargs)

    monkeypatch.setattr(generator_train, "teacher_forward", same_corruption)
    grads = record_clipped_grads(monkeypatch)
    args = (tmp_path / "tokenizer.pt", tmp_path / "pairs")
    train_generator(generator_config(steps=1), *args, tmp_path / "single", "cpu", model_overrides=GENERATOR_TINY)
    assert len(forwards) == 1 and len(grads) == 1, "grad_accum=1 keeps one forward and one clip per step"
    train_generator(generator_config(steps=1, grad_accum=2), *args, tmp_path / "accum", "cpu", model_overrides=GENERATOR_TINY)
    assert len(forwards) == 3 and len(grads) == 2, "two micro-batches, clipped once"
    assert close(grads[0], grads[1]), "the mean of two equal gradients is that gradient"
    assert close_weights(weights(tmp_path / "single" / "last.pt"), weights(tmp_path / "accum" / "last.pt"))
    with pytest.raises(ValueError):
        train_generator(generator_config(grad_accum=0), *args, tmp_path / "bad", "cpu", model_overrides=GENERATOR_TINY)


def test_ar_accumulating_one_batch_twice_matches_one_step(tiny_config, tmp_path, monkeypatch):
    from smolncm.data.prepare_ar import TokenWindows

    make_data(tiny_config, tmp_path)
    replay_same_draw(monkeypatch, TokenWindows)
    grads = record_clipped_grads(monkeypatch)
    config = ARTrainConfig(stage="pretrain", steps=1, tokens_per_batch=64, seq_len=16, warmup_steps=1,
                           eval_every=1, eval_tokens_per_batch=32, eval_batches=1)
    train_ar(config, tmp_path / "ar", tmp_path / "single", "cpu", config_overrides=AR_TINY)
    train_ar(replace(config, grad_accum=2), tmp_path / "ar", tmp_path / "accum", "cpu", config_overrides=AR_TINY)
    assert len(grads) == 2, "one clip per optimizer step"
    assert close(grads[0], grads[1]), "the mean of two equal gradients is that gradient"
    assert close_weights(weights(tmp_path / "single" / "last.pt"), weights(tmp_path / "accum" / "last.pt"))
    with pytest.raises(ValueError):
        train_ar(replace(config, grad_accum=0), tmp_path / "ar", tmp_path / "bad", "cpu", config_overrides=AR_TINY)


def run_two_processes(kind: str, root: Path) -> subprocess.CompletedProcess:
    env = {**os.environ, "OMP_NUM_THREADS": "2", "PYTHONWARNINGS": "ignore"}
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2",
               str(ROOT / "tests" / "ddp_entry.py"), kind, str(root)]
    return subprocess.run(command, capture_output=True, text=True, timeout=300, env=env, cwd=ROOT)


def test_two_process_data_parallel_training_runs(tiny_config, tmp_path):
    make_data(tiny_config, tmp_path)
    for kind in ("ar", "generator"):
        result = run_two_processes(kind, tmp_path)
        assert result.returncode == 0, f"{kind} failed:\n{result.stderr[-3000:]}"
        out = tmp_path / f"out-{kind}"
        assert torch.load(out / "last.pt", weights_only=False)["step"] == 6
        evals = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines() if "eval" in line]
        assert len(evals) == 2, "only rank 0 evaluates and logs"
