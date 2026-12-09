"""Gradient signal and noise at saved generator checkpoints (smolncm/generator/grad_noise.py).

    python scripts/grad_noise.py 600m=runs/a/generator.pt 1b=runs/b/generator.pt --tokenizer tok.pt \\
        --data data/generator/pretrain-150m --tokens-per-batch 4096 --batches 64 --out noise.json

Every checkpoint is measured on the same batches, drawn as training draws them.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smolncm.data.pairs import PairDataset  # noqa: E402
from smolncm.generator.batching import CanvasMix, to_device, to_generator_batch  # noqa: E402
from smolncm.generator.grad_noise import gradient_noise  # noqa: E402
from smolncm.generator.train import load_generator  # noqa: E402
from smolncm.tokenizer.checkpoint import load_tokenizer  # noqa: E402
from smolncm.train_utils import autocast_for  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="+", help="name=generator.pt")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="directory holding the split")
    parser.add_argument("--split", default="val")
    parser.add_argument("--stage", choices=("pretrain", "sft"), default="pretrain")
    parser.add_argument("--tokens-per-batch", type=int, default=4096)
    parser.add_argument("--batches", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--attention", default="sdpa")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    tokenizer = load_tokenizer(args.tokenizer, args.device)
    data = PairDataset(args.data / args.split)
    results = {}
    for item in args.checkpoints:
        name, path = item.split("=", 1)
        model = load_generator(Path(path), args.device)
        config = model.config
        # The same seed for every checkpoint: the same batches and the same corruption draws.
        rng = np.random.default_rng(args.seed)
        torch.manual_seed(args.seed)
        batches = (to_device(to_generator_batch(data.sample(args.tokens_per_batch, config.pad_id, rng), args.stage,
                                                config.max_regions, config.pad_id, rng, CanvasMix()), args.device)
                   for _ in range(args.batches))
        results[name] = gradient_noise(model, tokenizer, batches, attention=args.attention, autocast=autocast_for(args.device))
        r = results[name]
        print(f"{name:12s} loss {r['loss']:.3f}  batch grad norm {r['batch_grad_norm']:.3f} (sd {r['batch_grad_norm_sd']:.3f})  "
              f"signal {r['signal_norm']:.3f}  noise {r['noise_norm']:.3f}  noise/signal {r['noise_to_signal']:.1f}  "
              f"signal share {r['signal_share']:.1%}", flush=True)
        del model
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"tokens_per_batch": args.tokens_per_batch, "split": args.split, "stage": args.stage,
                                        "seed": args.seed, "checkpoints": results}, indent=1))


if __name__ == "__main__":
    main()
