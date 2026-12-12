"""Training loop for the NCM generator: pretraining on (prompt, canvas) pairs, then SFT.

Runs on one GPU, or data-parallel on several with torchrun. Resumes exactly from
<out_dir>/last.pt, and stops cleanly (checkpoint plus evaluation) at a deadline or when
<out_dir>/STOP appears.
"""

import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel

from smolncm.data.pairs import PairDataset
from smolncm.distributed import barrier, init_distributed, seed_step, should_stop, shutdown
from smolncm.generator.batching import CanvasMix, empty_some_prompts, to_device, to_generator_batch
from smolncm.generator.config import GeneratorConfig
from smolncm.generator.evaluate import evaluate_generator
from smolncm.generator.loss import generator_loss
from smolncm.generator.model import NCMGenerator
from smolncm.generator.teacher import teacher_forward
from smolncm.generator.word_loss import word_loss
from smolncm.tokenizer.checkpoint import load_tokenizer
from smolncm.train_utils import adamw_with_decay, autocast_for, load_resume, log_jsonl, lr_at, save_atomic

STOP_CHECK_EVERY = 10  # steps between deadline checks (each check syncs the ranks)


@dataclass(frozen=True)
class GeneratorTrainConfig:
    stage: str = "pretrain"  # or "sft"
    steps: int = 50_000
    tokens_per_batch: int = 65_536  # canvas plus prompt tokens, summed over all GPUs, per micro-batch
    grad_accum: int = 1  # micro-batches per optimizer step: a bigger effective batch on the same memory
    lr: float = 6e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 1_000
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    log_every: int = 50
    eval_every: int = 1_000
    checkpoint_every: int = 250  # resume checkpoint (model + optimizer); cheap, so frequent
    eval_tokens_per_batch: int = 8_192
    seed: int = 0
    attention: str = "auto"  # "auto" = FlexAttention on GPU, plain masked attention elsewhere
    compile: bool = False  # torch.compile the transformer layers
    deadline: float | None = None  # unix time: checkpoint, evaluate and stop once reached
    resume: bool = True  # continue from <out_dir>/last.pt if it exists
    drop_prompts: bool = False  # ablation: train without prompts (evaluation still uses them)
    # Ablation: hide the question on this share of training examples (SFT never did; guidance
    # compares against a pass without the question). 0: off.
    empty_prompt_rate: float = 0.0
    # Ablation: also keep running averages of the weights, one per decay, updated after every
    # optimizer step and saved as generator-ema<decay>.pt beside generator.pt.
    ema_decays: tuple[float, ...] = ()


def load_generator(path: Path, device: str, overrides: dict | None = None) -> NCMGenerator:
    """overrides switch on options the checkpoint was trained without (for example two_step when
    fine-tuning a one-step model); parameters those options add keep their fresh initial values."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = GeneratorConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in checkpoint["config"].items()})
    model = NCMGenerator(replace(config, **(overrides or {}))).to(device)
    state = checkpoint["model"]
    trim = model.config.trim_level
    if trim is not None and config.trim_level is None:
        # The trim level's BLANK row is new; the codebook rows carry over, BLANK keeps its fresh init.
        key = f"level_heads.{trim}.weight"
        own = model.state_dict()[key]
        state = {**state, key: torch.cat([state[key].to(own), own[state[key].shape[0]:]])}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or (missing and not overrides):
        raise RuntimeError(f"checkpoint does not fit the model: missing {missing}, unexpected {unexpected}")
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
    """Train one stage. SFT normally starts from the pretraining checkpoint (init_from).
    Returns the last evaluation (on rank 0; {} on the other ranks)."""
    if train_config.grad_accum < 1:
        raise ValueError(f"grad_accum must be at least 1, got {train_config.grad_accum}")
    run, device = init_distributed(device)
    torch.manual_seed(train_config.seed)  # same initial weights on every rank and every rerun
    tokenizer = load_tokenizer(tokenizer_path, device)
    if init_from is not None:
        model = load_generator(init_from, device, {k: v for k, v in (model_overrides or {}).items() if k != "layers"})
    else:
        model = NCMGenerator(GeneratorConfig.for_tokenizer(tokenizer.config, **(model_overrides or {}))).to(device)
    config = model.config
    optimizer = adamw_with_decay(model, train_config.lr, train_config.weight_decay, device)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path, resume_path = out_dir / "log.jsonl", out_dir / "last.pt"
    first_step = 1
    resumed = load_resume(resume_path, device) if train_config.resume else None
    averages = {decay: [p.detach().clone() for p in model.parameters()] for decay in train_config.ema_decays} if run.main else {}
    if resumed is not None:
        for decay, saved in resumed.get("ema", {}).items():
            if decay in averages:
                averages[decay] = [p.to(device) for p in saved]
        model.load_state_dict(resumed["model"])
        optimizer.load_state_dict(resumed["optimizer"])
        first_step = resumed["step"] + 1
    attention = _attention_backend(train_config.attention, device)
    if train_config.compile:
        for layer in model.layers:
            layer.compile(dynamic=True)
    net = DistributedDataParallel(model, device_ids=[run.local_rank] if device.startswith("cuda") else None) if run.world > 1 else model
    train_data = PairDataset(data_dir / "train")
    val_batches = _val_batches(PairDataset(data_dir / "val"), train_config, config, mix, device) if run.main else []
    autocast = autocast_for(device)
    per_rank = max(1, train_config.tokens_per_batch // run.world)
    if run.main:
        print(f"generator ({train_config.stage}): {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params, "
              f"{run.world} GPU(s), train {train_data.canvas_tokens:,} canvas positions, attention {attention}, "
              f"compile {train_config.compile}, starting at step {first_step}", flush=True)

    metrics: dict = {}
    grad_norms: list[float] = []  # since the last log line
    seen, start = 0, time.perf_counter()
    for step in range(first_step, train_config.steps + 1):
        rng = seed_step(train_config.seed, run, step)
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step - 1, train_config)
        losses, word_losses = [], []
        for micro in range(train_config.grad_accum):
            # Micro-batches draw one after another from the step's rng, so resume stays exact.
            pairs = train_data.sample(per_rank, config.pad_id, rng)
            batch = to_generator_batch(pairs, train_config.stage, config.max_regions, config.pad_id, rng, mix)
            if train_config.empty_prompt_rate > 0:
                # Its own random stream, so the examples and canvas sizes drawn from rng stay the ones a run
                # without this option draws: the two runs then differ only in which questions are hidden.
                hide = np.random.default_rng([train_config.seed, run.rank, step, micro, 1])
                batch = empty_some_prompts(batch, train_config.empty_prompt_rate, hide)
            batch = to_device(batch, device)
            if train_config.drop_prompts:
                batch = replace(batch, prompt_len=torch.zeros_like(batch.prompt_len))
            # Syncing gradients across GPUs once, on the last micro-batch, is enough for their sum.
            sync = nullcontext() if run.world == 1 or micro == train_config.grad_accum - 1 else net.no_sync()
            with sync:
                with autocast:
                    output, inputs = teacher_forward(net, tokenizer, batch, corrupt=True, attention=attention)
                    loss = generator_loss(output, inputs, weighting=config.loss_weighting)
                    total = loss.total
                    if config.word_loss_levels:
                        words = word_loss(output, inputs, batch, tokenizer, config, loss)
                        total = total + words.extra
                        word_losses.append(words.levels)
                    if loss.level0 is None and output.level0_logits is not None:
                        # Pretraining never grades level 0, but every parameter must take part in
                        # the graph for multi-GPU gradient syncing; this adds exactly zero.
                        total = total + 0.0 * output.level0_logits.sum()
                (total / train_config.grad_accum).backward()  # mean over micro-batches
            losses.append(loss)
            seen += (batch.answer.numel() + int(batch.prompt_len.sum())) * run.world
        # The norm before clipping: how large the step wanted to be, and how often the clip decided it.
        grad_norms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            for decay, average in averages.items():
                for kept, p in zip(average, model.parameters()):
                    kept.lerp_(p.detach(), 1.0 - decay)

        stop = step % STOP_CHECK_EVERY == 0 and should_stop(train_config.deadline, out_dir, run, device)
        last = stop or step == train_config.steps
        if run.main and step % train_config.log_every == 0:
            log_jsonl(log_path, {
                "step": step,
                "loss": _mean([loss.total for loss in losses]),
                "levels": [_mean(parts) for parts in zip(*(loss.levels for loss in losses))],
                "level0": _mean([loss.level0 for loss in losses]),
                **({"word_loss": [_mean(parts) for parts in zip(*word_losses)]} if word_losses else {}),
                "lr": optimizer.param_groups[0]["lr"],
                "grad_norm": round(sum(grad_norms) / len(grad_norms), 4),
                "clipped": round(sum(norm > train_config.grad_clip for norm in grad_norms) / len(grad_norms), 3),
                "tokens_per_s": int(seen / (time.perf_counter() - start)),
            })
            grad_norms = []
        if run.main and (step % train_config.checkpoint_every == 0 or last):
            save_atomic({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                         "config": asdict(config), "train_config": asdict(train_config), "ema": averages}, resume_path)
        if run.main and (step % train_config.eval_every == 0 or last):
            with autocast:
                metrics = evaluate_generator(model, tokenizer, val_batches)
            log_jsonl(log_path, {"step": step, "eval": metrics, **({"stopped_early": True} if stop else {})})
            save_atomic({"model": model.state_dict(), "config": asdict(config), "train_config": asdict(train_config),
                         "tokenizer": str(tokenizer_path), "step": step, "metrics": metrics}, out_dir / "generator.pt")
            names = [name for name, _ in model.named_parameters()]
            for decay, average in averages.items():
                # Evaluated by the benchmark, not here: metrics are the last weights'.
                save_atomic({"model": {**model.state_dict(), **dict(zip(names, average))}, "config": asdict(config),
                             "train_config": asdict(train_config), "tokenizer": str(tokenizer_path), "step": step,
                             "ema_decay": decay}, out_dir / f"generator-ema{decay:g}.pt")
        if last:
            break
        if step % train_config.eval_every == 0:
            barrier(run)  # the other ranks wait while rank 0 evaluates
    barrier(run)
    shutdown(run)
    return metrics


def _mean(parts: list) -> float | None:
    """Mean over the micro-batches that graded this part (a part can be ungraded, as level 0 is in pretraining)."""
    graded = [part.item() for part in parts if part is not None]
    return round(sum(graded) / len(graded), 4) if graded else None


def _val_batches(val_data: PairDataset, train_config: GeneratorTrainConfig, config: GeneratorConfig,
                 mix: CanvasMix, device: str) -> list:
    rng = np.random.default_rng(train_config.seed + 1)
    return [
        to_device(to_generator_batch(pairs, train_config.stage, config.max_regions, config.pad_id, rng, mix), device)
        for pairs in val_data.fixed_batches(train_config.eval_tokens_per_batch, config.pad_id)
    ]


def _attention_backend(choice: str, device: str) -> str:
    if choice == "auto":
        return "flex" if device.startswith("cuda") else "sdpa"
    if choice not in ("sdpa", "flex"):
        raise ValueError(f"attention must be auto, sdpa or flex, got {choice!r}")
    return choice
