"""Pick the fastest training settings for one model on this GPU: batch size per GPU and
torch.compile on or off, timed with scripts/benchmark_training.py. Writes the choice as JSON.

    python scripts/autotune.py --model generator --out runs/timing/generator.json
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=("generator", "ar"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokens-per-gpu", default="16384,65536", help="candidate batch sizes per GPU")
    parser.add_argument("--layers", type=int, default=None, help="smaller model, for rehearsals only")
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    trials = []
    for tokens in (int(t) for t in args.tokens_per_gpu.split(",")):
        for compile_ in (False, True):
            command = [sys.executable, "-W", "ignore", str(ROOT / "scripts" / "benchmark_training.py"),
                       "--model", args.model, "--tokens-per-batch", str(tokens), "--steps", str(args.steps),
                       "--warmup", str(args.warmup), "--device", args.device]
            command += ["--compile"] if compile_ else []
            command += ["--layers", str(args.layers)] if args.layers else []
            result = subprocess.run(command, capture_output=True, text=True)
            lines = [line for line in result.stdout.splitlines() if line.startswith("{")]
            if result.returncode != 0 or not lines:
                # Out of memory or a compile failure: this setting just isn't a candidate.
                trials.append({"tokens_per_gpu": tokens, "compile": compile_, "failed": result.stderr[-500:]})
            else:
                trials.append({"tokens_per_gpu": tokens, "compile": compile_, **json.loads(lines[-1])})
            print(json.dumps({k: trials[-1].get(k) for k in ("tokens_per_gpu", "compile", "tokens_per_s",
                                                              "achieved_tflops", "peak_memory_gb", "failed")}), flush=True)
    working = [t for t in trials if "tokens_per_s" in t]
    if not working:
        sys.exit("every setting failed; see the trials above")
    best = max(working, key=lambda t: t["tokens_per_s"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"best": best, "trials": trials}, indent=2))
    print(f"best: {best['tokens_per_gpu']} tokens/GPU, compile {best['compile']}, {best['tokens_per_s']:,} tokens/s")


if __name__ == "__main__":
    main()
