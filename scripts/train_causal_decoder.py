"""Train the causal decoder (smolncm/tokenizer/causal_decoder.py) against a frozen tokenizer.

Each batch: tokenizer data, the frozen tokenizer's canvas cut at a random level per row, and the
decoder predicts every token from that canvas and the tokens before it. Resumes from
<out>/last.pt; stops cleanly at --deadline.

    python scripts/train_causal_decoder.py --tokenizer runs/tok/tokenizer.pt --data data/tokenizer \
        --out runs/causal-dec --steps 15000 --device cuda
"""

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smolncm.data.buckets import BucketDataset  # noqa: E402
from smolncm.tokenizer.causal_decoder import (  # noqa: E402
    CausalDecoder, CausalDecoderConfig, decoder_loss, random_cutoff_canvas, save_causal_decoder)
from smolncm.tokenizer.checkpoint import load_tokenizer  # noqa: E402
from smolncm.train_utils import adamw_with_decay, autocast_for, load_resume, log_jsonl, lr_at, save_atomic  # noqa: E402


@dataclass(frozen=True)
class Schedule:
    lr: float
    min_lr_ratio: float
    warmup_steps: int
    steps: int


@torch.no_grad()
def evaluate(decoder: CausalDecoder, tokenizer, batches: list, levels: list[int], autocast) -> dict:
    """Teacher-forced loss and token accuracy from canvases cut at each of `levels`."""
    decoder.eval()
    out = {}
    for k in levels:
        loss = right = count = 0
        for tokens in batches:
            canvas, _ = random_cutoff_canvas(tokenizer, tokens, cutoff=k)
            with autocast:
                logits = decoder(canvas, tokens).float()
            loss += float(torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), tokens.reshape(-1), reduction="sum"))
            right += int((logits.argmax(-1) == tokens).sum())
            count += tokens.numel()
        out[str(k)] = {"loss": round(loss / count, 4), "accuracy": round(right / count, 4)}
    decoder.train()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/tokenizer"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=15_000)
    parser.add_argument("--tokens-per-batch", type=int, default=32_768)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--layers", type=int, default=4, help="left-to-right layers")
    parser.add_argument("--context-layers", type=int, default=1, help="layers that read the whole canvas once")
    parser.add_argument("--lowest-level", type=int, default=1, help="fewest levels a training canvas keeps")
    parser.add_argument("--eval-every", type=int, default=2_500)
    parser.add_argument("--eval-levels", default="4,6,8,10,12")
    parser.add_argument("--deadline", type=float, default=None, help="unix time to checkpoint, evaluate and stop")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    tokenizer = load_tokenizer(args.tokenizer, args.device)
    t = tokenizer.config
    decoder = CausalDecoder(CausalDecoderConfig(vocab_size=t.vocab_size, canvas_dim=t.dim, layers=args.layers,
                                                context_layers=args.context_layers, pad_id=t.pad_id)).to(args.device)
    optimizer = adamw_with_decay(decoder, args.lr, 0.01, args.device)
    schedule = Schedule(args.lr, 0.1, min(args.warmup_steps, args.steps), args.steps)
    args.out.mkdir(parents=True, exist_ok=True)
    log_path, resume_path = args.out / "log.jsonl", args.out / "last.pt"
    first = 1
    resumed = load_resume(resume_path, args.device)
    if resumed is not None:
        decoder.load_state_dict(resumed["model"])
        optimizer.load_state_dict(resumed["optimizer"])
        first = resumed["step"] + 1
    train_data, val_data = BucketDataset(args.data / "train"), BucketDataset(args.data / "val")
    val_batches = [b.to(args.device) for b in val_data.fixed_batches(8_192)]
    eval_levels = [k for k in (int(v) for v in args.eval_levels.split(",")) if k <= t.num_levels]
    autocast = autocast_for(args.device)
    print(f"causal decoder: {sum(p.numel() for p in decoder.parameters()) / 1e6:.1f}M params, {args.layers} + "
          f"{args.context_layers} layers, train {train_data.tokens:,} positions, starting at step {first}", flush=True)

    seen, start = 0, time.perf_counter()
    for step in range(first, args.steps + 1):
        rng = np.random.default_rng([args.seed, step])
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step - 1, schedule)
        tokens = train_data.sample(args.tokens_per_batch, rng).to(args.device, non_blocking=True)
        cut = torch.Generator().manual_seed(int(rng.integers(2**31)))
        canvas, _ = random_cutoff_canvas(tokenizer, tokens, cut, lowest=args.lowest_level)
        with autocast:
            loss = decoder_loss(decoder, canvas, tokens)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        seen += tokens.numel()
        stop = args.deadline is not None and step % 10 == 0 and time.time() >= args.deadline
        last = stop or step == args.steps
        if step % 50 == 0:
            log_jsonl(log_path, {"step": step, "loss": round(loss.item(), 4), "lr": optimizer.param_groups[0]["lr"],
                                 "tokens_per_s": int(seen / (time.perf_counter() - start))})
        if step % 500 == 0 or last:
            save_atomic({"model": decoder.state_dict(), "optimizer": optimizer.state_dict(), "step": step}, resume_path)
        if step % args.eval_every == 0 or last:
            metrics = evaluate(decoder, tokenizer, val_batches, eval_levels, autocast)
            log_jsonl(log_path, {"step": step, "eval": metrics, **({"stopped_early": True} if stop else {})})
            save_causal_decoder(decoder, args.out / "decoder.pt", step=step, metrics=metrics, tokenizer=str(args.tokenizer))
        if last:
            break


if __name__ == "__main__":
    main()
