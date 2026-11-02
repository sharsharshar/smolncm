"""Time training steps for one model with synthetic data, switches on or off.

Reports step time, tokens/s, measured training FLOPs per step, achieved TFLOP/s, peak memory,
and GPU-hours for 10B tokens at that speed. Synthetic data costs the same compute as real
data of the same shape, so no data prep is needed.

    .venv-gpu/bin/python scripts/benchmark_training.py --model generator --tokens-per-batch 8192
    .venv-gpu/bin/python scripts/benchmark_training.py --model generator --compile --attention flex
    python scripts/benchmark_training.py --model ar --tokens-per-batch 65536 --peak-tflops 989
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ncm_llm.ar import ar_config, build_ar  # noqa: E402
from ncm_llm.generator import GeneratorBatch, GeneratorConfig, NCMGenerator, generator_loss, teacher_forward  # noqa: E402
from ncm_llm.tokenizer import NCMTokenizer, TokenizerConfig  # noqa: E402
from ncm_llm.train_utils import adamw_with_decay, autocast_for  # noqa: E402


def tokenizer_setup(args):
    model = NCMTokenizer(TokenizerConfig()).to(args.device).train()
    if args.compile:
        model.decoder.compile(dynamic=True)
    length = args.regions * 32
    batch = max(1, args.tokens_per_batch // length)

    def step():
        tokens = torch.randint(1, 49_152, (batch, length), device=args.device)
        return model(tokens).loss, batch * length
    return model, step


def generator_setup(args):
    tokenizer = NCMTokenizer(TokenizerConfig()).to(args.device).eval().requires_grad_(False)
    overrides = {"layers": args.layers} if args.layers else {}
    model = NCMGenerator(GeneratorConfig.for_tokenizer(tokenizer.config, **overrides)).to(args.device).train()
    if args.compile:
        for layer in model.layers:
            layer.compile(dynamic=True)
    attention = ("flex" if args.device.startswith("cuda") else "sdpa") if args.attention == "auto" else args.attention
    length = args.regions * 32
    batch = max(1, args.tokens_per_batch // (length + args.prompt))

    def step(attention_override=None):
        data = GeneratorBatch(
            prompt=torch.randint(1, 49_152, (batch, args.prompt), device=args.device),
            prompt_len=torch.full((batch,), args.prompt, device=args.device),
            answer=torch.randint(1, 49_152, (batch, length), device=args.device),
            true_regions=torch.full((batch,), args.regions, device=args.device),
            canvas_regions=torch.full((batch,), args.regions, device=args.device),
            length_labeled=torch.ones(batch, dtype=torch.bool, device=args.device),
        )
        output = teacher_forward(model, tokenizer, data, corrupt=True, attention=attention_override or attention)
        return generator_loss(*output).total, batch * (length + args.prompt)
    return model, step


def ar_setup(args):
    overrides = {"num_hidden_layers": args.layers} if args.layers else {}
    model = build_ar(ar_config(**overrides)).to(args.device).train()
    if args.compile:
        model.compile()
    batch = max(1, args.tokens_per_batch // args.seq_len)

    def step():
        tokens = torch.randint(1, 49_152, (batch, args.seq_len), device=args.device)
        return model(input_ids=tokens, labels=tokens).loss, batch * args.seq_len
    return model, step


def measure_flops(step, model, autocast, generator: bool) -> float:
    """Training FLOPs for one step (forward + backward), counted on the plain attention path."""
    # The FLOP counter can't read SDPA calls whose keys/values have fewer heads than the
    # queries (Hugging Face's grouped-query path). For counting, make transformers repeat the
    # keys/values first: same math, same memory, countable shapes.
    from transformers.integrations import sdpa_attention

    original = sdpa_attention.use_gqa_in_sdpa
    sdpa_attention.use_gqa_in_sdpa = lambda *args, **kwargs: False
    try:
        counter = FlopCounterMode(display=False)
        with counter, autocast:
            loss, _ = step("sdpa") if generator else step()
        with counter:
            loss.backward()
    finally:
        sdpa_attention.use_gqa_in_sdpa = original
    model.zero_grad(set_to_none=True)
    return counter.get_total_flops()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=("tokenizer", "generator", "ar"), required=True)
    parser.add_argument("--tokens-per-batch", type=int, default=8192)
    parser.add_argument("--regions", type=int, default=8, help="canvas regions per example (tokenizer, generator)")
    parser.add_argument("--prompt", type=int, default=64, help="question tokens per example (generator)")
    parser.add_argument("--seq-len", type=int, default=2048, help="window length (ar)")
    parser.add_argument("--layers", type=int, default=None)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--attention", choices=("auto", "sdpa", "flex"), default="auto")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5, help="untimed steps first (compilation happens here)")
    parser.add_argument("--peak-tflops", type=float, default=None, help="device peak bf16 TFLOP/s, to report utilization")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(0)
    model, step = {"tokenizer": tokenizer_setup, "generator": generator_setup, "ar": ar_setup}[args.model](args)
    optimizer = adamw_with_decay(model, 1e-4, 0.1, args.device)
    autocast = autocast_for(args.device)
    flops = measure_flops(step, model, autocast, generator=args.model == "generator")

    def train_step() -> int:
        with autocast:
            loss, tokens = step()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return tokens

    sync = torch.cuda.synchronize if args.device.startswith("cuda") else (lambda: None)
    for _ in range(args.warmup):
        train_step()
    sync()
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    start, tokens = time.perf_counter(), 0
    for _ in range(args.steps):
        tokens += train_step()
    sync()
    seconds = (time.perf_counter() - start) / args.steps
    tokens_per_step = tokens / args.steps
    achieved = flops / seconds / 1e12
    result = {
        "model": args.model, "device": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else "cpu",
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
        "compile": args.compile, "attention": args.attention if args.model == "generator" else None,
        "tokens_per_step": int(tokens_per_step), "ms_per_step": round(seconds * 1000, 1),
        "tokens_per_s": int(tokens_per_step / seconds), "gflops_per_token": round(flops / tokens_per_step / 1e9, 3),
        "achieved_tflops": round(achieved, 1),
        "utilization": round(achieved / args.peak_tflops, 3) if args.peak_tflops else None,
        "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if args.device.startswith("cuda") else None,
        "gpu_hours_per_10b_tokens": round(10e9 / (tokens_per_step / seconds) / 3600, 1),
    }
    print(json.dumps(result))


if __name__ == "__main__":
    main()
