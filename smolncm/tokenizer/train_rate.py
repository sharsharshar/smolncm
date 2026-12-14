"""Tokenizer training on (prompt, answer) pairs with a code prior alongside.

The prior always trains, on the hard codes, so every run logs how predictable its codes are.
With a rate weight above zero the encoder is also penalized for codes the prior finds unlikely.
"""

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from smolncm.data.pairs import PairBatch, PairDataset
from smolncm.distributed import Run, seed_step, should_stop
from smolncm.tokenizer.config import TokenizerConfig
from smolncm.tokenizer.evaluate import evaluate
from smolncm.tokenizer.model import NCMTokenizer
from smolncm.tokenizer.prior import CodePrior, PriorConfig, rate_terms
from smolncm.tokenizer.train import TrainConfig
from smolncm.train_utils import autocast_for, load_resume, log_jsonl, lr_at, save_atomic

RUN = Run()


@dataclass(frozen=True)
class RateConfig:
    weight: float = 0.0  # nats of rate per text token count this much next to the reconstruction loss
    start_step: int = 3_000  # the weight is zero up to here, so the codebooks settle first
    full_step: int = 5_000  # and rises linearly to `weight` here
    batch_share: float = 0.25  # share of each batch's rows the prior and the rate term see; the rest is cost only
    # With a weight above zero, stop when the penalty is destroying the tokenizer: held-out
    # accuracy from all levels this far under its value before the penalty began, or the
    # mean share of level 1 to 4 codes in use below kill_usage.
    kill_accuracy_drop: float = 0.01
    kill_usage: float = 0.25


def weight_at(step: int, rate: RateConfig) -> float:
    ramp = (step - rate.start_step) / max(1, rate.full_step - rate.start_step)
    return rate.weight * min(1.0, max(0.0, ramp))


@torch.no_grad()
def evaluate_prior(model: NCMTokenizer, prior: CodePrior, batches: list[PairBatch]) -> dict:
    """Held out: the prior's cross-entropy on the hard codes, the soft rate, and how sharp the soft assignment is."""
    was_training = model.training, prior.training
    model.eval(), prior.eval()
    levels = model.config.num_levels
    hard, mass, soft, tokens = torch.zeros(levels), torch.zeros(levels), 0.0, 0
    for batch in batches:
        terms = rate_terms(model, prior, model(batch.canvas), batch.canvas, batch.prompt, batch.prompt_len, with_grad=False)
        hard += terms.hard_nats.float().cpu() * terms.tokens
        mass += terms.hard_mass.float().cpu() * terms.tokens
        soft += float(terms.rate) * terms.tokens
        tokens += terms.tokens
    model.train(was_training[0]), prior.train(was_training[1])
    hard_nats = (hard / tokens).tolist()
    return {"hard_nats": hard_nats, "hard_nats_total": sum(hard_nats), "soft_rate": soft / tokens,
            "hard_mass": (mass / tokens).tolist(), "temperature": prior.temperature.tolist()}


def _kill_reason(metrics: dict, reference: float | None, rate: RateConfig) -> str | None:
    accuracy, usage = metrics["accuracy_by_levels"][-1], float(np.mean(metrics["coverage"][:4]))
    if reference is not None and accuracy < reference - rate.kill_accuracy_drop:
        return f"held-out accuracy {accuracy:.4f} fell more than {rate.kill_accuracy_drop} under {reference:.4f}"
    if usage < rate.kill_usage:
        return f"level 1 to 4 codes in use {usage:.3f} is under {rate.kill_usage}"
    return None


def train_rate(model_config: TokenizerConfig, prior_config: PriorConfig, train_config: TrainConfig, rate: RateConfig,
               data_dir: Path, prefix_embeddings: Path, out_dir: Path, device: str) -> dict:
    """Train tokenizer and prior together. Returns the last evaluation."""
    torch.manual_seed(train_config.seed)
    train_data, val_data = PairDataset(data_dir / "train"), PairDataset(data_dir / "val")
    for data in (train_data, val_data):
        if (data.region_size, data.max_regions) != (model_config.region_size, model_config.max_regions):
            raise ValueError("data was prepared with a different region size or max regions than the model")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path, resume_path = out_dir / "log.jsonl", out_dir / "last.pt"
    pad = model_config.pad_id

    model = NCMTokenizer(model_config).to(device)
    prior = CodePrior(model_config, prior_config, torch.load(prefix_embeddings, map_location="cpu")).to(device)
    resumed = load_resume(resume_path, device) if train_config.resume else None
    if resumed is None:
        first = train_data.sample_canvas(train_config.init_sequences * 8 * model_config.region_size, pad,
                                         np.random.default_rng(train_config.seed))
        model.init_codebooks(first.canvas.to(device))
    else:
        model.load_state_dict(resumed["model"])
        prior.load_state_dict(resumed["prior"])
    adamw = dict(lr=train_config.lr, betas=(0.9, 0.95), weight_decay=train_config.weight_decay)
    # Two optimizers and two clips: the prior must not change what the tokenizer's own
    # gradient step would have been, or the no-penalty arm stops being a plain tokenizer.
    optimizer, prior_optimizer = torch.optim.AdamW(model.parameters(), **adamw), torch.optim.AdamW(prior.parameters(), **adamw)
    first_step, reference = 1, None
    if resumed is not None:
        optimizer.load_state_dict(resumed["optimizer"])
        prior_optimizer.load_state_dict(resumed["prior_optimizer"])
        first_step, reference = resumed["step"] + 1, resumed["reference"]

    def on_device(batch: PairBatch) -> PairBatch:
        return PairBatch(batch.prompt.to(device), batch.prompt_len.to(device), batch.canvas.to(device), batch.regions)

    val_batches = [on_device(b) for b in val_data.fixed_batches(train_config.eval_tokens_per_batch, pad)]
    autocast = autocast_for(device)
    print(f"tokenizer: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params, prior "
          f"{sum(p.numel() for p in prior.parameters()) / 1e6:.1f}M, train {train_data.canvas_tokens:,} / "
          f"val {val_data.canvas_tokens:,} canvas tokens, rate weight {rate.weight}, device {device}")

    metrics: dict = {}
    seen, start = 0, time.perf_counter()
    for step in range(first_step, train_config.steps + 1):
        rng = seed_step(train_config.seed, RUN, step)
        for group in (*optimizer.param_groups, *prior_optimizer.param_groups):
            group["lr"] = lr_at(step - 1, train_config)
        batch = on_device(train_data.sample_canvas(train_config.tokens_per_batch, pad, rng))
        weight = weight_at(step, rate)
        count = batch.canvas.shape[0]
        rows = torch.from_numpy(np.sort(rng.choice(count, size=max(1, round(count * rate.batch_share)), replace=False))).to(device)
        with autocast:
            out = model(batch.canvas)
            terms = rate_terms(model, prior, out, batch.canvas, batch.prompt, batch.prompt_len, with_grad=weight > 0, rows=rows)
        loss = out.loss + weight * terms.rate if weight > 0 else out.loss
        (loss + terms.prior_loss).backward()  # disjoint parameters: each loss reaches only its own model
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)
        torch.nn.utils.clip_grad_norm_(prior.parameters(), train_config.grad_clip)
        optimizer.step(), prior_optimizer.step()
        optimizer.zero_grad(set_to_none=True), prior_optimizer.zero_grad(set_to_none=True)
        seen += batch.canvas.numel()

        if step % train_config.log_every == 0:
            log_jsonl(log_path, {
                "step": step,
                "loss": round(loss.item(), 4),
                "reconstruction": round(out.reconstruction_loss.item(), 4),
                "commitment": round(out.commitment_loss.item(), 5),
                "prior_nats": round(terms.prior_loss.item(), 4),
                "soft_rate": round(terms.rate.item(), 4),
                "rate_weight": round(weight, 5),
                "lr": optimizer.param_groups[0]["lr"],
                "tokens_per_s": int(seen / (time.perf_counter() - start)),
                # The prior and the soft assignment sit beside a model that already fills most of an L40S.
                **({"gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)} if device.startswith("cuda") else {}),
            })
        stop = step % 10 == 0 and should_stop(train_config.deadline, out_dir, RUN, device)
        last = stop or step == train_config.steps
        killed = None
        if step % train_config.eval_every == 0 or last:
            with autocast:
                metrics = evaluate(model, [b.canvas for b in val_batches])
                metrics["prior"] = evaluate_prior(model, prior, val_batches)
            if step <= rate.start_step:
                reference = metrics["accuracy_by_levels"][-1]
            elif rate.weight > 0:
                killed = _kill_reason(metrics, reference, rate)
            log_jsonl(log_path, {"step": step, "eval": metrics, **({"stopped_early": True} if stop else {}),
                                 **({"killed": killed} if killed else {})})
            save_atomic(
                {"model": model.state_dict(), "config": asdict(model_config), "train_config": asdict(train_config),
                 "rate_config": asdict(rate), "step": step, "metrics": metrics},
                out_dir / "tokenizer.pt",
            )
            save_atomic({"model": prior.state_dict(), "config": asdict(prior_config), "step": step}, out_dir / "prior.pt")
            if killed:
                (out_dir / ".killed").write_text(killed + "\n")
        if step % train_config.checkpoint_every == 0 or last:
            save_atomic({"model": model.state_dict(), "prior": prior.state_dict(), "optimizer": optimizer.state_dict(),
                         "prior_optimizer": prior_optimizer.state_dict(), "step": step, "reference": reference}, resume_path)
        if last or killed:
            break
    return metrics
