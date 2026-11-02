"""Training loop for the NCM tokenizer."""

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from ncm_llm.data.buckets import BucketDataset
from ncm_llm.tokenizer.config import TokenizerConfig
from ncm_llm.tokenizer.evaluate import evaluate
from ncm_llm.tokenizer.model import NCMTokenizer
from ncm_llm.train_utils import autocast_for, log_jsonl, lr_at


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 20_000
    tokens_per_batch: int = 32_768
    lr: float = 5e-4  # the paper's tokenizers used 3e-4 to 5e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 1_000
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    log_every: int = 50
    eval_every: int = 1_000
    eval_tokens_per_batch: int = 16_384
    init_sequences: int = 1_024  # longest-bucket rows used for k-means initialization
    seed: int = 0
    compile: bool = False  # torch.compile the decoder, which holds most of the compute


def train(
    model_config: TokenizerConfig, train_config: TrainConfig, data_dir: Path, out_dir: Path, device: str
) -> dict:
    """Train, evaluating and checkpointing every eval_every steps. Returns the last evaluation."""
    torch.manual_seed(train_config.seed)
    rng = np.random.default_rng(train_config.seed)
    train_data, val_data = BucketDataset(data_dir / "train"), BucketDataset(data_dir / "val")
    for data in (train_data, val_data):
        if (data.region_size, data.max_regions) != (model_config.region_size, model_config.max_regions):
            raise ValueError("data was prepared with a different region size or max regions than the model")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "log.jsonl"

    model = NCMTokenizer(model_config).to(device)
    model.init_codebooks(train_data.init_sample(train_config.init_sequences).to(device))
    if train_config.compile:
        model.decoder.compile(dynamic=True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_config.lr, betas=(0.9, 0.95), weight_decay=train_config.weight_decay
    )
    val_batches = [b.to(device) for b in val_data.fixed_batches(train_config.eval_tokens_per_batch)]
    autocast = autocast_for(device)
    print(f"tokenizer: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params, "
          f"train {train_data.tokens:,} / val {val_data.tokens:,} positions, device {device}")

    metrics: dict = {}
    seen, start = 0, time.perf_counter()
    for step in range(1, train_config.steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step - 1, train_config)
        tokens = train_data.sample(train_config.tokens_per_batch, rng).to(device, non_blocking=True)
        with autocast:
            out = model(tokens)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        seen += tokens.numel()

        if step % train_config.log_every == 0:
            log_jsonl(log_path, {
                "step": step,
                "loss": round(out.loss.item(), 4),
                "reconstruction": round(out.reconstruction_loss.item(), 4),
                "commitment": round(out.commitment_loss.item(), 5),
                "lr": optimizer.param_groups[0]["lr"],
                "tokens_per_s": int(seen / (time.perf_counter() - start)),
            })
        if step % train_config.eval_every == 0 or step == train_config.steps:
            with autocast:
                metrics = evaluate(model, val_batches)
            log_jsonl(log_path, {"step": step, "eval": metrics})
            torch.save(
                {"model": model.state_dict(), "config": asdict(model_config), "train_config": asdict(train_config),
                 "step": step, "metrics": metrics},
                out_dir / "tokenizer.pt",
            )
    return metrics
