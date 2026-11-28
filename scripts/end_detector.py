"""Train the end detector (smolncm/generator/end_detector.py) on the model's own answers.

collect: answer SFT training questions as the benchmark would (level 0's guess, the same levels),
         keep the last pass averaged per kept region, and label the region the reference ends in
         (capped at the regions kept, since the detector only cuts). Shardable across processes.
train:   fit the head on the collected answers, report held-out accuracy, save it.

    python scripts/end_detector.py collect --ncm runs/gen-sft-big/sft/generator.pt --tokenizer TOK \
        --data data/generator/sft/train --n 20000 --levels 12 --shard 0/4 --out runs/end-det/features-0.pt
    python scripts/end_detector.py train --features runs/end-det/features-*.pt --out runs/end-det/detector.pt
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smolncm.bench import regions_needed  # noqa: E402
from smolncm.data.pairs import PairDataset  # noqa: E402
from smolncm.generator.end_detector import end_accuracy, save_end_detector, train_end_detector  # noqa: E402
from smolncm.generator.generate import GenerationSettings, generate  # noqa: E402
from smolncm.generator.train import load_generator  # noqa: E402
from smolncm.tokenizer.checkpoint import load_tokenizer  # noqa: E402


def collect(args) -> None:
    model = load_generator(args.ncm, args.device).eval()
    tokenizer = load_tokenizer(args.tokenizer, args.device).eval()
    pad_id, region = model.config.pad_id, model.config.region_size
    data = PairDataset(args.data)
    rows = [(g, r) for g in data.groups for r in range(len(g.canvas))]
    picks = sorted(np.random.default_rng(args.seed).choice(len(rows), size=min(args.n, len(rows)), replace=False))
    shard, shards = (int(v) for v in args.shard.split("/"))
    features, targets, kept, needed = [], [], [], []
    for qid, i in enumerate(picks):
        if qid % shards != shard:
            continue
        group, row = rows[i]
        prompt = group.prompts[group.offsets[row]: group.offsets[row + 1]].tolist()
        answer = group.canvas[row].tolist()
        tokens = answer.index(pad_id) if pad_id in answer else len(answer)
        gen = generate(model, tokenizer, prompt, GenerationSettings(percentile=args.percentile, seed=qid,
                                                                    levels=args.levels, keep_end_features=True))
        f = gen.end_features
        need = regions_needed(tokens, region)
        features.append(f.half().cpu())
        targets.append(min(need, f.shape[0]) - 1)
        kept.append(f.shape[0])
        needed.append(need)
        if len(targets) % 500 == 0:
            print(f"{len(targets)} answers collected", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"features": features, "targets": targets, "kept": kept, "needed": needed,
                "ncm": str(args.ncm), "levels": args.levels, "percentile": args.percentile}, args.out)
    print(f"wrote {len(targets)} answers to {args.out}")


def train(args) -> None:
    features, targets, kept, needed = [], [], [], []
    for path in args.features:
        part = torch.load(path, weights_only=False)
        features += [f.float() for f in part["features"]]
        targets += part["targets"]
        kept += part["kept"]
        needed += part["needed"]
    n = len(targets)
    order = np.random.default_rng(args.seed).permutation(n)
    held = set(order[: int(n * args.held_out)].tolist())
    fit = [i for i in range(n) if i not in held]
    test = sorted(held)
    detector = train_end_detector([features[i] for i in fit], [targets[i] for i in fit], dim=features[0].shape[1],
                                  steps=args.steps, lr=args.lr, seed=args.seed, device=args.device)
    detector = detector.cpu()
    acc = end_accuracy(detector, [features[i] for i in test], [targets[i] for i in test])
    # Without the detector every kept region stays: right only where the answer fills them all.
    keep_all = float(np.mean([targets[i] == kept[i] - 1 for i in test]))
    picks = [detector.pick(features[i]) for i in test]
    within = float(np.mean([abs(p - targets[i]) <= 1 for p, i in zip(picks, test)]))
    cut = float(np.mean([p < kept[i] - 1 for p, i in zip(picks, test)]))
    too_short = float(np.mean([p < targets[i] for p, i in zip(picks, test)]))
    print(f"{n} answers ({len(fit)} to fit, {len(test)} held out); kept regions too many on "
          f"{np.mean([kept[i] > needed[i] for i in range(n)]):.1%}, too few on {np.mean([kept[i] < needed[i] for i in range(n)]):.1%}")
    print(f"held out: end region exact {acc:.1%} (keeping every region: {keep_all:.1%}), within 1 {within:.1%}, "
          f"cuts {cut:.1%} of answers, cuts below the reference's end {too_short:.1%}")
    save_end_detector(detector, args.out, answers=n, held_out_exact=acc, keep_all_exact=keep_all,
                      features=[str(p) for p in args.features])
    print(f"wrote {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--ncm", type=Path, required=True)
    c.add_argument("--tokenizer", type=Path, required=True)
    c.add_argument("--data", type=Path, default=Path("data/generator/sft/train"))
    c.add_argument("--n", type=int, default=20000)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--percentile", type=float, default=0.7)
    c.add_argument("--levels", type=int, default=None, help="as the benchmark will run (None: all)")
    c.add_argument("--shard", default="0/1")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    t = sub.add_parser("train")
    t.add_argument("--features", type=Path, nargs="+", required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--held-out", type=float, default=0.1)
    t.add_argument("--steps", type=int, default=3000)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    collect(args) if args.command == "collect" else train(args)


if __name__ == "__main__":
    main()
