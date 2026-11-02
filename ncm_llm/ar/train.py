"""Training loop for the AR baseline, mirroring the generator's: same schedule, optimizer,
batch size and evaluation cadence, so the only difference is the method."""

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from transformers import LlamaForCausalLM

from ncm_llm.ar.model import ar_config, build_ar
from ncm_llm.ar.sft import ARBatch, ar_sft_batch
from ncm_llm.data.pairs import PairDataset
from ncm_llm.data.prepare_ar import TokenWindows
from ncm_llm.train_utils import adamw_with_decay, autocast_for, log_jsonl, lr_at

PAD_ID = 0


@dataclass(frozen=True)
class ARTrainConfig:
    stage: str = "pretrain"  # or "sft"
    steps: int = 50_000
    tokens_per_batch: int = 65_536
    seq_len: int = 2048  # pretraining windows
    lr: float = 6e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 1_000
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    log_every: int = 50
    eval_every: int = 1_000
    eval_tokens_per_batch: int = 8_192
    eval_batches: int = 4
    seed: int = 0
    compile: bool = False  # torch.compile the model


def train_ar(
    train_config: ARTrainConfig,
    data_dir: Path,
    out_dir: Path,
    device: str,
    init_from: Path | None = None,
    config_overrides: dict | None = None,
) -> dict:
    """Pretraining reads data/ar/pretrain; SFT reads the generator's SFT pairs and normally
    starts from the pretraining checkpoint. Returns the last evaluation."""
    if train_config.stage not in ("pretrain", "sft"):
        raise ValueError(f"stage must be pretrain or sft, got {train_config.stage!r}")
    torch.manual_seed(train_config.seed)
    rng = np.random.default_rng(train_config.seed)
    model = (LlamaForCausalLM.from_pretrained(init_from) if init_from else build_ar(ar_config(**(config_overrides or {}))))
    model = model.to(device)
    if train_config.compile:
        model.compile()
    next_batch, val_batches = _data(train_config, data_dir, rng)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "log.jsonl"
    optimizer = adamw_with_decay(model, train_config.lr, train_config.weight_decay, device)
    autocast = autocast_for(device)
    print(f"ar ({train_config.stage}): {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params, device {device}")

    metrics: dict = {}
    seen, start = 0, time.perf_counter()
    for step in range(1, train_config.steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step - 1, train_config)
        batch = _to(next_batch(), device)
        model.train()
        with autocast:
            loss = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, labels=batch.labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        seen += int(batch.attention_mask.sum())

        if step % train_config.log_every == 0:
            log_jsonl(log_path, {"step": step, "loss": round(loss.item(), 4), "lr": optimizer.param_groups[0]["lr"],
                                 "tokens_per_s": int(seen / (time.perf_counter() - start))})
        if step % train_config.eval_every == 0 or step == train_config.steps:
            with autocast:
                metrics = _evaluate(model, val_batches, device)
            log_jsonl(log_path, {"step": step, "eval": metrics})
            model.save_pretrained(out_dir / "model")
            (out_dir / "train_config.json").write_text(json.dumps(asdict(train_config), indent=2))
    return metrics


def _data(config: ARTrainConfig, data_dir: Path, rng: np.random.Generator):
    """(function returning the next training batch, evaluation batches as (real, blank-prompt) pairs)."""
    if config.stage == "pretrain":
        train, val = TokenWindows(data_dir / "train"), TokenWindows(data_dir / "val")
        windows = max(1, config.tokens_per_batch // config.seq_len)
        eval_rows = max(1, config.eval_tokens_per_batch // config.seq_len)
        val_batches = [(_lm_batch(w), None) for w in val.fixed_batches(eval_rows, config.seq_len, config.eval_batches)]
        return (lambda: _lm_batch(train.sample(windows, config.seq_len, rng))), val_batches
    train, val = PairDataset(data_dir / "train"), PairDataset(data_dir / "val")
    val_batches = [(ar_sft_batch(p, PAD_ID), ar_sft_batch(p, PAD_ID, blank_prompt=True))
                   for p in val.fixed_batches(config.eval_tokens_per_batch, PAD_ID)]
    return (lambda: ar_sft_batch(train.sample(config.tokens_per_batch, PAD_ID, rng), PAD_ID)), val_batches


def _lm_batch(tokens: torch.Tensor) -> ARBatch:
    return ARBatch(tokens, torch.ones_like(tokens), tokens.clone())


def _to(batch: ARBatch, device: str) -> ARBatch:
    return ARBatch(*(t.to(device, non_blocking=True) for t in (batch.input_ids, batch.attention_mask, batch.labels)))


@torch.no_grad()
def _evaluate(model: LlamaForCausalLM, batches, device: str) -> dict:
    """Mean loss over held-out data; for SFT also the blank-the-prompt test."""
    model.eval()
    def mean_loss(batch: ARBatch) -> float:
        batch = _to(batch, device)
        return float(model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, labels=batch.labels).loss)
    real = [mean_loss(r) for r, _ in batches]
    metrics = {"loss": sum(real) / len(real)}
    if batches[0][1] is not None:
        blank = [mean_loss(b) for _, b in batches]
        metrics["prompt_dependence"] = sum(blank) / sum(real) - 1
    return metrics
