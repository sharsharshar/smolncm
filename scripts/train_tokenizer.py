"""Train the NCM tokenizer on data from prepare_tokenizer_data.py.

Local smoke run:  uv run python scripts/train_tokenizer.py --steps 20 --eval-every 20 --tokens-per-batch 2048 --eval-tokens-per-batch 512
H100:             python scripts/train_tokenizer.py --tokens-per-batch 65536
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smolncm.tokenizer import TokenizerConfig  # noqa: E402
from smolncm.tokenizer.train import TrainConfig, train  # noqa: E402


def main() -> None:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/tokenizer"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/tokenizer"))
    parser.add_argument("--steps", type=int, default=defaults.steps)
    parser.add_argument("--tokens-per-batch", type=int, default=defaults.tokens_per_batch)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--warmup-steps", type=int, default=defaults.warmup_steps)
    parser.add_argument("--eval-every", type=int, default=defaults.eval_every)
    parser.add_argument("--eval-tokens-per-batch", type=int, default=defaults.eval_tokens_per_batch)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--schedule", default=None, help="codes per region at each level, e.g. 1,2,4,8,16,32")
    parser.add_argument("--codebook-size", type=int, default=None, help="entries in every level's codebook")
    parser.add_argument("--codebook-sizes", default=None,
                        help="entries per level, one number per schedule entry, e.g. 4096,4096,256")
    parser.add_argument("--encoder-layers", type=int, default=0,
                        help="transformer layers inside each region before quantizing; 0 quantizes bare embeddings")
    parser.add_argument("--decoder-layers", type=int, default=None, help="canvas decoder depth")
    parser.add_argument("--prefix-embeddings", type=Path, default=None,
                        help="frozen token embedding table (.pt); with it --data is generator pair data and a code "
                             "prior trains alongside, reading the prompt and the levels below")
    parser.add_argument("--rate-weight", type=float, default=0.0,
                        help="penalize the encoder for codes the prior finds unlikely, per nat per text token")
    parser.add_argument("--rate-start", type=int, default=3000, help="the rate weight is zero up to this step")
    parser.add_argument("--rate-full", type=int, default=5000, help="and reaches --rate-weight at this step")
    parser.add_argument("--rate-batch-share", type=float, default=0.25, help="share of each batch the prior sees")
    parser.add_argument("--prequant-norm", action="store_true", help="normalize vectors before quantizing")
    parser.add_argument("--untie-output", action="store_true", help="separate output layer for word scores")
    parser.add_argument("--level-filter", action="store_true", help="learned in-region filter after each level")
    parser.add_argument("--interpolate", action="store_true",
                        help="area shrink and linear expand inside regions; allows entries such as 3, 6, 12, 24")
    parser.add_argument("--ema-decay", type=float, default=None, help="codebook moving-average decay")
    parser.add_argument("--dead-fraction", type=float, default=None,
                        help="restart entries used less than this share of an even split; 0 turns restarts off")
    parser.add_argument("--compile", action="store_true", help="torch.compile (decided by the runbook's timing run)")
    parser.add_argument("--deadline", type=float, default=None, help="unix time to checkpoint, evaluate and stop")
    parser.add_argument("--checkpoint-every", type=int, default=defaults.checkpoint_every)
    parser.add_argument("--no-resume", action="store_true", help="ignore an existing last.pt and start over")
    args = parser.parse_args()

    train_config = replace(
        defaults,
        steps=args.steps,
        tokens_per_batch=args.tokens_per_batch,
        lr=args.lr,
        warmup_steps=min(args.warmup_steps, args.steps),
        eval_every=args.eval_every,
        eval_tokens_per_batch=args.eval_tokens_per_batch, compile=args.compile, deadline=args.deadline,
        checkpoint_every=args.checkpoint_every, resume=not args.no_resume,
    )
    config = replace(TokenizerConfig(), interpolate=args.interpolate)
    if args.schedule:
        schedule = tuple(int(n) for n in args.schedule.split(","))
        config = replace(config, schedule=schedule, codebook_sizes=(config.codebook_sizes[0],) * len(schedule))
    if args.codebook_size:
        config = replace(config, codebook_sizes=(args.codebook_size,) * config.num_levels)
    if args.codebook_sizes:
        config = replace(config, codebook_sizes=tuple(int(n) for n in args.codebook_sizes.split(",")))
    config = replace(config, encoder_layers=args.encoder_layers,
                     decoder_layers=args.decoder_layers or config.decoder_layers)
    config = replace(config, prequant_norm=args.prequant_norm, tie_output=not args.untie_output,
                     level_filter=args.level_filter, ema_decay=args.ema_decay or config.ema_decay)
    if args.dead_fraction is not None:
        config = replace(config, dead_fraction=args.dead_fraction)
    if args.prefix_embeddings:
        from smolncm.tokenizer.prior import PriorConfig
        from smolncm.tokenizer.train_rate import RateConfig, train_rate

        rate = RateConfig(weight=args.rate_weight, start_step=args.rate_start, full_step=args.rate_full,
                          batch_share=args.rate_batch_share)
        metrics = train_rate(config, PriorConfig(), train_config, rate, args.data, args.prefix_embeddings, args.out,
                             args.device)
    else:
        metrics = train(config, train_config, args.data, args.out, args.device)
    print("final:", metrics)


if __name__ == "__main__":
    main()
