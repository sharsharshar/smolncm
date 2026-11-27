"""Train the AR baseline: pretraining on the same documents as NCM, then the same SFT.

Local smoke run:  uv run python scripts/train_ar.py --stage pretrain --steps 5 --eval-every 5 --tokens-per-batch 4096 --seq-len 512 --layers 2
                  (keep --eval-tokens-per-batch small on CPU: the 49k-token output layer is slow there)
H100:             python scripts/train_ar.py --stage pretrain
                  python scripts/train_ar.py --stage sft --init-from checkpoints/ar-pretrain/model
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smolncm.ar.train import ARTrainConfig, train_ar  # noqa: E402


def main() -> None:
    defaults = ARTrainConfig()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("pretrain", "sft"), required=True)
    parser.add_argument("--data", type=Path, default=None, help="default: data/ar/pretrain or data/generator/sft")
    parser.add_argument("--out", type=Path, default=None, help="default: checkpoints/ar-<stage>")
    parser.add_argument("--init-from", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=defaults.steps)
    parser.add_argument("--tokens-per-batch", type=int, default=defaults.tokens_per_batch, help="per micro-batch")
    parser.add_argument("--grad-accum", type=int, default=defaults.grad_accum,
                        help="micro-batches per optimizer step; effective batch is grad-accum x tokens-per-batch")
    parser.add_argument("--seq-len", type=int, default=defaults.seq_len)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--warmup-steps", type=int, default=defaults.warmup_steps)
    parser.add_argument("--eval-every", type=int, default=defaults.eval_every)
    parser.add_argument("--eval-tokens-per-batch", type=int, default=defaults.eval_tokens_per_batch)
    parser.add_argument("--layers", type=int, default=None, help="override depth, for quick local runs only")
    parser.add_argument("--compile", action="store_true", help="torch.compile (decided by the runbook's timing run)")
    parser.add_argument("--deadline", type=float, default=None, help="unix time to checkpoint, evaluate and stop")
    parser.add_argument("--checkpoint-every", type=int, default=defaults.checkpoint_every)
    parser.add_argument("--seed", type=int, default=defaults.seed, help="data order (and fresh weights, if any)")
    parser.add_argument("--no-resume", action="store_true", help="ignore an existing last.pt and start over")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.stage == "sft" and args.init_from is None:
        print("warning: SFT without --init-from trains from scratch", file=sys.stderr)
    config = replace(defaults, stage=args.stage, steps=args.steps, tokens_per_batch=args.tokens_per_batch,
                     grad_accum=args.grad_accum, seq_len=args.seq_len, lr=args.lr, warmup_steps=min(args.warmup_steps, args.steps),
                     eval_every=args.eval_every, eval_tokens_per_batch=args.eval_tokens_per_batch,
                     compile=args.compile, deadline=args.deadline, checkpoint_every=args.checkpoint_every,
                     resume=not args.no_resume, seed=args.seed)
    data = args.data or (Path("data/ar/pretrain") if args.stage == "pretrain" else Path("data/generator/sft"))
    overrides = {"num_hidden_layers": args.layers} if args.layers else None
    metrics = train_ar(config, data, args.out or Path("checkpoints") / f"ar-{args.stage}", args.device,
                       args.init_from, overrides)
    print("final:", metrics)


if __name__ == "__main__":
    main()
