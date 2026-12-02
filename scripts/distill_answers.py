"""Have an AR teacher answer every question of a prepared SFT set, for sequence-level distillation.

    python scripts/distill_answers.py --ar runs/ar-sft-big/sft/model --data data/generator/sft/train --out runs/kd/teacher

Answers are written in chunks (answers-00000.npz, ...); a chunk that exists is skipped, so an
interrupted run picks up where it stopped and --shard i/n splits the work over processes.
scripts/build_distilled_sft.py turns the chunks into a training set.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smolncm.data.pairs import PairDataset  # noqa: E402
from smolncm.distill import ar_answers, same_length_batches, save_teacher_chunk, teacher_order  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ar", type=Path, required=True, help="the teacher: a saved AR model directory")
    parser.add_argument("--data", type=Path, required=True, help="prepared pairs, e.g. data/generator/sft/train")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=512, help="the benchmark's limit, and the longest canvas")
    parser.add_argument("--chunk-rows", type=int, default=4096)
    parser.add_argument("--max-rows", type=int, default=256, help="most questions answered at once")
    parser.add_argument("--token-budget", type=int, default=160_000, help="most tokens (prompt + answer) held at once")
    parser.add_argument("--temperature", type=float, default=0.0, help="0 is greedy, as the AR is benchmarked")
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0, help="sampling only: each batch is seeded from this and its place")
    parser.add_argument("--shard", default="0/1", help="i/n: do the chunks whose number is i modulo n")
    parser.add_argument("--reverse", action="store_true",
                        help="take the chunks last first, so a second machine on the same shard meets the first in the middle")
    parser.add_argument("--from-chunk", type=int, default=0,
                        help="skip chunks numbered below this (the number in the file name), so another machine can start in the middle")
    parser.add_argument("--limit-chunks", type=int, default=None, help="stop after this many chunks (rehearsals)")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    shard, shards = (int(v) for v in args.shard.split("/"))

    from transformers import LlamaForCausalLM

    data = PairDataset(args.data)
    order = teacher_order(data)
    model = LlamaForCausalLM.from_pretrained(args.ar).to(args.device).eval()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "meta.json").write_text(json.dumps({
        "ar": str(args.ar), "data": str(args.data), "questions": len(order["row"]), "chunk_rows": args.chunk_rows,
        "max_new_tokens": args.max_new_tokens, "temperature": args.temperature, "top_p": args.top_p, "seed": args.seed}, indent=1))

    chunks = range(0, len(order["row"]), args.chunk_rows)
    done = 0
    for number, start in (reversed(list(enumerate(chunks))) if args.reverse else enumerate(chunks)):
        path = args.out / f"answers-{number:05d}.npz"
        if number % shards != shard or number < args.from_chunk or path.exists():
            continue
        if args.limit_chunks is not None and done >= args.limit_chunks:
            break
        group, row, length = (order[k][start : start + args.chunk_rows] for k in ("group", "row", "length"))
        answers: list = [None] * len(row)
        began = time.perf_counter()
        for b, batch in enumerate(same_length_batches(length, args.max_rows, args.token_budget, args.max_new_tokens)):
            prompts = [data.groups[int(group[i])].prompts[data.groups[int(group[i])].offsets[int(row[i])] :
                                                          data.groups[int(group[i])].offsets[int(row[i]) + 1]].tolist() for i in batch]
            out = ar_answers(model, prompts, args.max_new_tokens, args.device, temperature=args.temperature, top_p=args.top_p,
                             seed=args.seed + 100_003 * number + b)
            for i, answer in zip(batch, out):
                answers[int(i)] = answer
        save_teacher_chunk(path, group, row, answers)
        done += 1
        seconds = time.perf_counter() - began
        tokens = sum(len(t) for t, _ in answers)
        print(f"chunk {number + 1}/{len(chunks)}  {len(row)} questions, prompt length {int(length[0])}-{int(length[-1])}  "
              f"{tokens / seconds:,.0f} answer tokens/s  {seconds:.0f} s  "
              f"hit the limit {np.mean([h for _, h in answers]):.1%}  mean answer {tokens / len(row):.0f} tokens", flush=True)
    if args.device.startswith("cuda"):
        print(f"peak memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


if __name__ == "__main__":
    main()
