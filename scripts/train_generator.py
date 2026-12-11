"""Train the NCM generator: pretraining first, then SFT starting from the pretraining checkpoint.

Local smoke run:  uv run python scripts/train_generator.py --stage pretrain --steps 10 --eval-every 10 --tokens-per-batch 2048 --layers 2
H100:             python scripts/train_generator.py --stage pretrain
                  python scripts/train_generator.py --stage sft --init-from checkpoints/generator-pretrain/generator.pt
"""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smolncm.generator.batching import CanvasMix  # noqa: E402
from smolncm.generator.train import GeneratorTrainConfig, train_generator  # noqa: E402


def main() -> None:
    defaults = GeneratorTrainConfig()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("pretrain", "sft"), required=True)
    parser.add_argument("--tokenizer", type=Path, default=Path("checkpoints/tokenizer/tokenizer.pt"))
    parser.add_argument("--data", type=Path, default=None, help="default: data/generator/<stage>")
    parser.add_argument("--out", type=Path, default=None, help="default: checkpoints/generator-<stage>")
    parser.add_argument("--init-from", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=defaults.steps)
    parser.add_argument("--tokens-per-batch", type=int, default=defaults.tokens_per_batch, help="per micro-batch")
    parser.add_argument("--grad-accum", type=int, default=defaults.grad_accum,
                        help="micro-batches per optimizer step; effective batch is grad-accum x tokens-per-batch")
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--warmup-steps", type=int, default=defaults.warmup_steps)
    parser.add_argument("--eval-every", type=int, default=defaults.eval_every)
    parser.add_argument("--eval-tokens-per-batch", type=int, default=defaults.eval_tokens_per_batch)
    parser.add_argument("--layers", type=int, default=None, help="override depth, for quick local runs only")
    parser.add_argument("--two-step", action="store_true",
                        help="choose full-resolution levels in two passes; with --init-from it is switched on for fine-tuning")
    parser.add_argument("--two-step-random", action="store_true",
                        help="with --two-step: train the second pass on a random half per example, not every other position")
    parser.add_argument("--two-step-span", type=int, nargs=2, default=None, metavar=("FIRST", "LAST"),
                        help="with --two-step: the 0-based levels chosen in two passes, both included "
                             "(default: the full-resolution levels)")
    parser.add_argument("--corrective-targets", action="store_true",
                        help="ablation: grade later levels on the code that repairs the corrupted input canvas")
    parser.add_argument("--slot-sticker", action="store_true", help="ablation: learned slot-in-region vector per level")
    parser.add_argument("--pad-regions", action="store_true",
                        help="length fix: spare regions of a too-big SFT canvas are padded at every level, never BLANK")
    parser.add_argument("--trim-level", type=int, default=None,
                        help="second trim: this level (1-based, as in DESIGN.md; 4 = 4 positions per region at 12 "
                             "levels) gets its own BLANK; SFT from a checkpoint without one adds it")
    parser.add_argument("--trim-sketch-share", type=float, default=0.5,
                        help="second trim: share of too-big canvases whose spare regions hold the model's own sketch "
                             "(the rest hold another answer's codes)")
    parser.add_argument("--rollout", choices=("pass", "generate"), default=None,
                        help="rollout training: the fine levels are fed the model's own picks, each made from the "
                             "true canvas (pass) or from the canvas built so far, as at inference (generate)")
    parser.add_argument("--rollout-from", type=int, default=5,
                        help="rollout: first level (1-based, as in DESIGN.md) whose codes on the canvas are the model's own")
    parser.add_argument("--rollout-repair", action="store_true",
                        help="rollout: grade later levels on the code that repairs their canvas, not the true code")
    parser.add_argument("--corruption-range", default=None,
                        help="ablation: code corruption sliding evenly from HIGH at level 1 to LOW at the last fed level, "
                             "as HIGH,LOW (default 0.65,0.35)")
    parser.add_argument("--corruption-random", action="store_true",
                        help="ablation: one corruption rate per example, uniform from 0 to 1, level 1 never corrupted")
    parser.add_argument("--loss-weighting", choices=("level", "code"), default=None,
                        help="ablation: every level counts equally (default) or every code does, so fine levels count more")
    parser.add_argument("--word-loss-levels", type=int, nargs="+", default=None,
                        help="placement-tolerant word loss at these levels (1-based, as in DESIGN.md)")
    parser.add_argument("--word-loss-weight", type=float, default=None, help="word loss weight, in levels (default 1)")
    parser.add_argument("--word-loss-code-weight", type=float, default=None,
                        help="weight left on the code loss at the word-loss levels (default 1)")
    parser.add_argument("--word-loss-skip", type=float, default=None,
                        help="cost of a slot or an answer word left unmatched (default 3)")
    parser.add_argument("--empty-prompt-rate", type=float, default=defaults.empty_prompt_rate,
                        help="ablation: share of training examples whose question is hidden (trains the pass guidance uses)")
    parser.add_argument("--ema-decays", default="",
                        help="ablation: also save running averages of the weights, e.g. 0.99,0.995")
    parser.add_argument("--canvas-mix", default=None,
                        help="SFT canvas sizes as exact,too_big,too_small,max_extra,max_fewer (default 0.6,0.25,0.15,3,2)")
    parser.add_argument("--canvas-offsets", type=Path, default=None,
                        help="SFT canvas sizes from a scripts/level0_offsets.py file (its blended offsets); "
                             "replaces --canvas-mix")
    parser.add_argument("--attention", choices=("auto", "sdpa", "flex"), default=defaults.attention)
    parser.add_argument("--compile", action="store_true", help="torch.compile (decided by the runbook's timing run)")
    parser.add_argument("--deadline", type=float, default=None, help="unix time to checkpoint, evaluate and stop")
    parser.add_argument("--checkpoint-every", type=int, default=defaults.checkpoint_every)
    parser.add_argument("--seed", type=int, default=defaults.seed, help="data order and corruption (and fresh weights, if any)")
    parser.add_argument("--no-resume", action="store_true", help="ignore an existing last.pt and start over")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.stage == "sft" and args.init_from is None:
        print("warning: SFT without --init-from trains from scratch", file=sys.stderr)
    train_config = replace(
        defaults, stage=args.stage, steps=args.steps, tokens_per_batch=args.tokens_per_batch, grad_accum=args.grad_accum,
        lr=args.lr, warmup_steps=min(args.warmup_steps, args.steps), eval_every=args.eval_every,
        eval_tokens_per_batch=args.eval_tokens_per_batch, attention=args.attention, compile=args.compile,
        deadline=args.deadline, checkpoint_every=args.checkpoint_every, resume=not args.no_resume, seed=args.seed,
        ema_decays=tuple(float(d) for d in args.ema_decays.split(",") if d), empty_prompt_rate=args.empty_prompt_rate,
    )
    overrides = {"layers": args.layers} if args.layers else {}
    if args.slot_sticker:
        overrides["slot_sticker"] = True
    if args.two_step:
        overrides["two_step"] = True
    if args.two_step_random:
        overrides["two_step_random"] = True
    if args.two_step_span:
        overrides["two_step_span"] = tuple(args.two_step_span)
    if args.corrective_targets:
        overrides["corrective_targets"] = True
    if args.pad_regions:
        overrides["pad_regions"] = True
    if args.trim_level is not None:
        overrides |= {"trim_level": args.trim_level - 1, "trim_sketch_share": args.trim_sketch_share}
    if args.rollout is not None:
        overrides |= {"rollout": args.rollout, "rollout_from": args.rollout_from - 1, "rollout_repair": args.rollout_repair}
    if args.corruption_range:
        high, low = (float(v) for v in args.corruption_range.split(","))
        # One rate per level except the last; the level count is the tokenizer's.
        steps = len(torch.load(args.tokenizer, map_location="cpu", weights_only=False)["config"]["schedule"]) - 1
        overrides["corruption"] = tuple(round(high + (low - high) * i / max(1, steps - 1), 4) for i in range(steps))
    if args.corruption_random:
        overrides["corruption_random"] = True
    if args.loss_weighting:
        overrides["loss_weighting"] = args.loss_weighting
    if args.word_loss_levels:
        overrides["word_loss_levels"] = tuple(level - 1 for level in args.word_loss_levels)
        for name in ("word_loss_weight", "word_loss_code_weight", "word_loss_skip"):
            if getattr(args, name) is not None:
                overrides[name] = getattr(args, name)
    overrides = overrides or None
    mix = CanvasMix()
    if args.canvas_mix:
        a, b, c, extra, fewer = args.canvas_mix.split(",")
        mix = CanvasMix(float(a), float(b), float(c), int(extra), int(fewer))
    if args.canvas_offsets:
        offsets = json.loads(args.canvas_offsets.read_text())["offsets"]
        mix = CanvasMix(offsets=tuple((int(k), float(p)) for k, p in offsets.items()))
    metrics = train_generator(
        train_config, args.tokenizer, args.data or Path("data/generator") / args.stage,
        args.out or Path("checkpoints") / f"generator-{args.stage}", args.device, args.init_from, overrides, mix,
    )
    print("final:", metrics)


if __name__ == "__main__":
    main()
