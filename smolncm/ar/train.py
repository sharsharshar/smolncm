"""Training loop for the AR baseline, mirroring the generator's: same schedule, optimizer,
batch size, evaluation cadence, multi-GPU setup and resume, so the only difference is the method."""

import json
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel
from transformers import LlamaForCausalLM

from smolncm.ar.model import ar_config, build_ar
from smolncm.ar.sft import ARBatch, ar_sft_batch, first_rows_within
from smolncm.data.pairs import PairDataset
from smolncm.data.prepare_ar import TokenWindows
from smolncm.distributed import barrier, init_distributed, seed_step, should_stop, shutdown
from smolncm.train_utils import adamw_with_decay, autocast_for, load_resume, log_jsonl, lr_at, save_atomic

PAD_ID = 0
STOP_CHECK_EVERY = 10


@dataclass(frozen=True)
class ARTrainConfig:
    stage: str = "pretrain"  # or "sft"
    steps: int = 50_000
    tokens_per_batch: int = 65_536  # summed over all GPUs, per micro-batch
    grad_accum: int = 1  # micro-batches per optimizer step: a bigger effective batch on the same memory
    seq_len: int = 2048  # pretraining windows
    lr: float = 6e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 1_000
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    log_every: int = 50
    eval_every: int = 1_000
    checkpoint_every: int = 250
    eval_tokens_per_batch: int = 8_192
    eval_batches: int = 4
    seed: int = 0
    compile: bool = False  # torch.compile the model
    deadline: float | None = None  # unix time: checkpoint, evaluate and stop once reached
    resume: bool = True  # continue from <out_dir>/last.pt if it exists


def train_ar(
    train_config: ARTrainConfig,
    data_dir: Path,
    out_dir: Path,
    device: str,
    init_from: Path | None = None,
    config_overrides: dict | None = None,
) -> dict:
    """Pretraining reads data/ar/pretrain; SFT reads the generator's SFT pairs and normally
    starts from the pretraining checkpoint. Returns the last evaluation (rank 0)."""
    if train_config.stage not in ("pretrain", "sft"):
        raise ValueError(f"stage must be pretrain or sft, got {train_config.stage!r}")
    if train_config.grad_accum < 1:
        raise ValueError(f"grad_accum must be at least 1, got {train_config.grad_accum}")
    run, device = init_distributed(device)
    torch.manual_seed(train_config.seed)  # same initial weights on every rank and every rerun
    model = LlamaForCausalLM.from_pretrained(init_from) if init_from else build_ar(ar_config(**(config_overrides or {})))
    model = model.to(device)
    optimizer = adamw_with_decay(model, train_config.lr, train_config.weight_decay, device)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path, resume_path = out_dir / "log.jsonl", out_dir / "last.pt"
    first_step = 1
    resumed = load_resume(resume_path, device) if train_config.resume else None
    if resumed is not None:
        model.load_state_dict(resumed["model"])
        optimizer.load_state_dict(resumed["optimizer"])
        first_step = resumed["step"] + 1
    if train_config.compile:
        model.compile()
    net = DistributedDataParallel(model, device_ids=[run.local_rank] if device.startswith("cuda") else None) if run.world > 1 else model
    per_rank = max(1, train_config.tokens_per_batch // run.world)
    sample, val_batches = _data(train_config, data_dir, per_rank, load_val=run.main)
    autocast = autocast_for(device)
    if run.main:
        print(f"ar ({train_config.stage}): {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params, "
              f"{run.world} GPU(s), compile {train_config.compile}, starting at step {first_step}", flush=True)

    metrics: dict = {}
    seen, start = 0, time.perf_counter()
    for step in range(first_step, train_config.steps + 1):
        rng = seed_step(train_config.seed, run, step)
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step - 1, train_config)
        model.train()
        losses = []
        for micro in range(train_config.grad_accum):
            # Micro-batches draw one after another from the step's rng, so resume stays exact.
            batch = _to(sample(rng), device)
            # Syncing gradients across GPUs once, on the last micro-batch, is enough for their sum.
            sync = nullcontext() if run.world == 1 or micro == train_config.grad_accum - 1 else net.no_sync()
            with sync:
                with autocast:
                    loss = net(input_ids=batch.input_ids, attention_mask=batch.attention_mask, labels=batch.labels).loss
                (loss / train_config.grad_accum).backward()  # mean over micro-batches
            losses.append(loss.detach())
            seen += int(batch.attention_mask.sum()) * run.world
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        stop = step % STOP_CHECK_EVERY == 0 and should_stop(train_config.deadline, out_dir, run, device)
        last = stop or step == train_config.steps
        if run.main and step % train_config.log_every == 0:
            log_jsonl(log_path, {"step": step, "loss": round(torch.stack(losses).mean().item(), 4),
                                 "lr": optimizer.param_groups[0]["lr"],
                                 "tokens_per_s": int(seen / (time.perf_counter() - start))})
        if run.main and (step % train_config.checkpoint_every == 0 or last):
            save_atomic({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                         "train_config": asdict(train_config)}, resume_path)
        if run.main and (step % train_config.eval_every == 0 or last):
            with autocast:
                metrics = _evaluate(model, val_batches, device)
            log_jsonl(log_path, {"step": step, "eval": metrics, **({"stopped_early": True} if stop else {})})
            model.save_pretrained(out_dir / "model")
            (out_dir / "train_config.json").write_text(json.dumps(asdict(train_config), indent=2))
        if last:
            break
        if step % train_config.eval_every == 0:
            barrier(run)
    barrier(run)
    shutdown(run)
    return metrics


def _data(config: ARTrainConfig, data_dir: Path, per_rank: int, load_val: bool):
    """(function from a step's rng to that step's batch, evaluation batches as (real, blank-prompt) pairs)."""
    if config.stage == "pretrain":
        train = TokenWindows(data_dir / "train")
        windows = max(1, per_rank // config.seq_len)
        val_batches = []
        if load_val:
            eval_rows = max(1, config.eval_tokens_per_batch // config.seq_len)
            val = TokenWindows(data_dir / "val")
            val_batches = [(_lm_batch(w), None) for w in val.fixed_batches(eval_rows, config.seq_len, config.eval_batches)]
        return (lambda rng: _lm_batch(train.sample(windows, config.seq_len, rng))), val_batches
    train = PairDataset(data_dir / "train")
    val_batches = []
    if load_val:
        val = PairDataset(data_dir / "val")
        budget = config.eval_tokens_per_batch
        val_batches = [(first_rows_within(ar_sft_batch(p, PAD_ID), budget),
                        first_rows_within(ar_sft_batch(p, PAD_ID, blank_prompt=True), budget))
                       for p in val.fixed_batches(budget, PAD_ID)]
    return (lambda rng: ar_sft_batch(train.sample(per_rank, PAD_ID, rng), PAD_ID)), val_batches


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
    model.train()
    return metrics
