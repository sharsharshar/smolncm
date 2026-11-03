"""Small pieces shared by the tokenizer and generator training loops."""

import json
import math
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Protocol

import torch


class ScheduleConfig(Protocol):
    lr: float
    min_lr_ratio: float
    warmup_steps: int
    steps: int


def lr_at(step: int, config: ScheduleConfig) -> float:
    """Linear warmup, then cosine decay to min_lr_ratio * lr."""
    if step < config.warmup_steps:
        return config.lr * (step + 1) / config.warmup_steps
    progress = (step - config.warmup_steps) / max(1, config.steps - config.warmup_steps)
    floor = config.min_lr_ratio
    return config.lr * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))


def autocast_for(device: str):
    # bf16 where the GPU supports it (A100, H100, L4, RTX 30xx and newer); otherwise plain fp32.
    if device.startswith("cuda") and torch.cuda.is_bf16_supported():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def adamw_with_decay(model: torch.nn.Module, lr: float, weight_decay: float, device: str) -> torch.optim.Optimizer:
    """The optimizer both NCM and AR train with, so the comparison doesn't hinge on it.
    Weight decay on matrices only; norms and the like are left alone, as in most LM recipes."""
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [
        {"params": [p for p in params if p.dim() >= 2], "weight_decay": weight_decay},
        {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), fused=device.startswith("cuda"))


def save_atomic(payload: dict, path: Path) -> None:
    """torch.save through a temporary file, so a crash or preemption mid-write never leaves
    a half-written checkpoint where the last good one was."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_resume(path: Path, device: str) -> dict | None:
    """The resume checkpoint at `path` if there is one."""
    return torch.load(path, map_location=device, weights_only=False) if path.exists() else None


def log_jsonl(path: Path, record: dict) -> None:
    print(json.dumps(record), flush=True)
    with path.open("a") as handle:
        handle.write(json.dumps(record) + "\n")
