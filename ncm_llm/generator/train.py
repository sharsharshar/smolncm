"""Training loop for the NCM generator: pretraining on (prompt, canvas) pairs, then SFT."""

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from ncm_llm.data.pairs import PairDataset
from ncm_llm.generator.batching import CanvasMix, to_device, to_generator_batch
from ncm_llm.generator.config import GeneratorConfig
from ncm_llm.generator.evaluate import evaluate_generator
from ncm_llm.generator.loss import generator_loss
from ncm_llm.generator.model import NCMGenerator
from ncm_llm.generator.teacher import teacher_forward
from ncm_llm.tokenizer.checkpoint import load_tokenizer
from ncm_llm.train_utils import adamw_with_decay, autocast_for, log_jsonl, lr_at


@dataclass(frozen=True)
class GeneratorTrainConfig:
    stage: str = "pretrain"  # or "sft"
    steps: int = 50_000
    tokens_per_batch: int = 65_536  # canvas plus prompt tokens
    lr: float = 6e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 1_000
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    log_every: int = 50
    eval_every: int = 1_000
    eval_tokens_per_batch: int = 8_192
    seed: int = 0
    attention: str = "auto"  # "auto" = FlexAttention on GPU, plain masked attention elsewhere
    compile: bool = False  # torch.compile the transformer layers


def load_generator(path: Path, device: str) -> NCMGenerator:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = GeneratorConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in checkpoint["config"].items()})
    model = NCMGenerator(config).to(device)
    model.load_state_dict(checkpoint["model"])
    return model


def train_generator(
    train_config: GeneratorTrainConfig,
    tokenizer_path: Path,
    data_dir: Path,
    out_dir: Path,
    device: str,
    init_from: Path | None = None,
    model_overrides: dict | None = None,
    mix: CanvasMix = CanvasMix(),
) -> dict:
    """Train one stage, evaluating and checkpointing every eval_every steps. SFT normally
    starts from the pretraining checkpoint (init_from). Returns the last evaluation."""
    torch.manual_seed(train_config.seed)
    rng = np.random.default_rng(train_config.seed)
    tokenizer = load_tokenizer(tokenizer_path, device)
    if init_from is not None:
        model = load_generator(init_from, device)
    else:
        model = NCMGenerator(GeneratorConfig.for_tokenizer(tokenizer.config, **(model_overrides or {}))).to(device)
    config = model.config
    attention = _attention_backend(train_config.attention, device)
    if train_config.compile:
        for layer in model.layers:
            layer.compile(dynamic=True)
    train_data, val_data = PairDataset(data_dir / "train"), PairDataset(data_dir / "val")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "log.jsonl"
    val_rng = np.random.default_rng(train_config.seed + 1)
    val_batches = [
        to_device(to_generator_batch(pairs, train_config.stage, config.max_regions, config.pad_id, val_rng, mix), device)
        for pairs in val_data.fixed_batches(train_config.eval_tokens_per_batch, config.pad_id)
    ]
    optimizer = adamw_with_decay(model, train_config.lr, train_config.weight_decay, device)
    autocast = autocast_for(device)
    print(f"generator ({train_config.stage}): {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params, "
          f"train {train_data.canvas_tokens:,} canvas positions, device {device}, attention {attention}, "
          f"compile {train_config.compile}")

    metrics: dict = {}
    seen, start = 0, time.perf_counter()
    for step in range(1, train_config.steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step - 1, train_config)
        pairs = train_data.sample(train_config.tokens_per_batch, config.pad_id, rng)
        batch = to_device(to_generator_batch(pairs, train_config.stage, config.max_regions, config.pad_id, rng, mix), device)
        with autocast:
            loss = generator_loss(*teacher_forward(model, tokenizer, batch, corrupt=True, attention=attention),
                                  weighting=config.loss_weighting)
        loss.total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        seen += batch.answer.numel() + int(batch.prompt_len.sum())

        if step % train_config.log_every == 0:
            log_jsonl(log_path, {
                "step": step,
                "loss": round(loss.total.item(), 4),
                "levels": [None if part is None else round(part.item(), 4) for part in loss.levels],
                "level0": None if loss.level0 is None else round(loss.level0.item(), 4),
                "lr": optimizer.param_groups[0]["lr"],
                "tokens_per_s": int(seen / (time.perf_counter() - start)),
            })
        if step % train_config.eval_every == 0 or step == train_config.steps:
            with autocast:
                metrics = evaluate_generator(model, tokenizer, val_batches)
            log_jsonl(log_path, {"step": step, "eval": metrics})
            torch.save(
                {"model": model.state_dict(), "config": asdict(config), "train_config": asdict(train_config),
                 "tokenizer": str(tokenizer_path), "step": step, "metrics": metrics},
                out_dir / "generator.pt",
            )
    return metrics


def _attention_backend(choice: str, device: str) -> str:
    if choice == "auto":
        return "flex" if device.startswith("cuda") else "sdpa"
    if choice not in ("sdpa", "flex"):
        raise ValueError(f"attention must be auto, sdpa or flex, got {choice!r}")
    return choice
