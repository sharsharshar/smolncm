"""Training loop for the NCM tokenizer."""

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from ncm_llm.data.buckets import BucketDataset
from ncm_llm.tokenizer.config import TokenizerConfig
from ncm_llm.tokenizer.evaluate import evaluate
from ncm_llm.tokenizer.model import NCMTokenizer
from ncm_llm.distributed import Run, seed_step, should_stop
from ncm_llm.train_utils import autocast_for, load_resume, log_jsonl, lr_at, save_atomic

RUN = Run()  # the tokenizer trains on one GPU: its codebook updates would need extra syncing across GPUs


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
    checkpoint_every: int = 250  # resume checkpoint (model + optimizer)
    deadline: float | None = None  # unix time: checkpoint, evaluate and stop once reached
    resume: bool = True  # continue from <out_dir>/last.pt if it exists


def train(
    model_config: TokenizerConfig, train_config: TrainConfig, data_dir: Path, out_dir: Path, device: str
) -> dict:
    """Train, evaluating and checkpointing every eval_every steps. Returns the last evaluation."""
    torch.manual_seed(train_config.seed)
    train_data, val_data = BucketDataset(data_dir / "train"), BucketDataset(data_dir / "val")
    for data in (train_data, val_data):
        if (data.region_size, data.max_regions) != (model_config.region_size, model_config.max_regions):
            raise ValueError("data was prepared with a different region size or max regions than the model")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path, resume_path = out_dir / "log.jsonl", out_dir / "last.pt"

    model = NCMTokenizer(model_config).to(device)
    resumed = load_resume(resume_path, device) if train_config.resume else None
    if resumed is None:
        model.init_codebooks(train_data.init_sample(train_config.init_sequences).to(device))
    else:
        model.load_state_dict(resumed["model"])  # codebooks and their running stats are buffers in here
    if train_config.compile:
        model.decoder.compile(dynamic=True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_config.lr, betas=(0.9, 0.95), weight_decay=train_config.weight_decay
    )
    first_step = 1
    if resumed is not None:
        optimizer.load_state_dict(resumed["optimizer"])
        first_step = resumed["step"] + 1
    val_batches = [b.to(device) for b in val_data.fixed_batches(train_config.eval_tokens_per_batch)]
    autocast = autocast_for(device)
    print(f"tokenizer: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params, "
          f"train {train_data.tokens:,} / val {val_data.tokens:,} positions, device {device}")

    metrics: dict = {}
    seen, start = 0, time.perf_counter()
    for step in range(first_step, train_config.steps + 1):
        rng = seed_step(train_config.seed, RUN, step)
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
        stop = step % 10 == 0 and should_stop(train_config.deadline, out_dir, RUN, device)
        last = stop or step == train_config.steps
        if step % train_config.checkpoint_every == 0 or last:
            save_atomic({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step}, resume_path)
        if step % train_config.eval_every == 0 or last:
            with autocast:
                metrics = evaluate(model, val_batches)
            log_jsonl(log_path, {"step": step, "eval": metrics, **({"stopped_early": True} if stop else {})})
            save_atomic(
                {"model": model.state_dict(), "config": asdict(model_config), "train_config": asdict(train_config),
                 "step": step, "metrics": metrics},
                out_dir / "tokenizer.pt",
            )
        if last:
            break
    return metrics
