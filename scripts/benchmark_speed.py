"""Time answer generation for NCM at several tokenizer schedules against the AR baseline.

    uv run python scripts/benchmark_speed.py --device cuda --out runs/speed/latest

Weights are random: latency depends on shapes, not on what the models learned, so this answers
"how many levels can NCM afford before it stops being faster than AR" without training anything.
Both models write answers of the same fixed length (level 0, MORE, BLANK and end-of-answer are
switched off). NCM time covers the question pass, one pass per level and the tokenizer's decoder;
AR time covers greedy decoding with its key/value cache. Quality is not measured here.
"""

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smolncm.ar.model import MATCHED_264M, ar_config, build_ar  # noqa: E402
from smolncm.generator.config import GeneratorConfig  # noqa: E402
from smolncm.generator.model import LevelBlock, NCMGenerator  # noqa: E402
from smolncm.tokenizer import NCMTokenizer, TokenizerConfig  # noqa: E402


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def _timed(fn, device: str, repeats: int, warmup: int) -> float:
    """Median seconds of fn() over `repeats` runs, after `warmup` untimed ones."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        _sync(device)
        start = time.perf_counter()
        fn()
        _sync(device)
        times.append(time.perf_counter() - start)
    return sorted(times)[len(times) // 2]


def build_ncm(schedule: tuple[int, ...], layers: int | None, device: str, interpolate: bool = False):
    tokenizer_config = replace(TokenizerConfig(), schedule=schedule, codebook_sizes=(4096,) * len(schedule),
                               prequant_norm=True, tie_output=False, level_filter=True, interpolate=interpolate)
    tokenizer = NCMTokenizer(tokenizer_config).to(device).eval()
    # Corruption only acts in training; any valid rates do for timing.
    config = GeneratorConfig(schedule=schedule, codebook_sizes=(4096,) * len(schedule),
                             corruption=(0.5,) * (len(schedule) - 1), interpolate=interpolate,
                             **({"layers": layers} if layers else {}))
    return NCMGenerator(config).to(device).eval(), tokenizer


@torch.no_grad()
def ncm_answers(model: NCMGenerator, tokenizer: NCMTokenizer, prompt: torch.Tensor, regions: int) -> int:
    """A batch of fixed-size answers: the same passes generate() makes, picking greedily."""
    config = model.config
    batch = prompt.shape[0]
    prompt_len = torch.full((batch,), prompt.shape[1], device=prompt.device)
    cache = model.encode_prompt(prompt, prompt_len)
    ids = []
    for level in range(config.num_levels):
        if level == 0:
            canvas = torch.zeros(batch, regions * config.schedule[0], config.canvas_dim, device=prompt.device)
        else:
            canvas = tokenizer.quantizer.down(level, tokenizer.quantizer.canvas_from_ids(ids))
        valid = torch.ones(canvas.shape[:2], dtype=torch.bool, device=prompt.device)
        logits = model(None, None, [LevelBlock(level, canvas, valid)], False, cache=cache).level_logits[0]
        ids.append(logits[..., : config.codebook_sizes[level]].argmax(dim=-1))
    tokenizer.decode(ids).argmax(dim=-1)
    return config.num_levels


@torch.no_grad()
def ar_answers(model, prompt: torch.Tensor, tokens: int, **generate_kwargs) -> None:
    model.generate(prompt, max_new_tokens=tokens, min_new_tokens=tokens, do_sample=False, eos_token_id=None,
                   pad_token_id=0, **generate_kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--schedules", nargs="+", default=[
        "1,2,8,32", "1,2,8,32,32,32,32", "1,2,8,32,32,32,32,32,32", "1,2,8,32,32,32,32,32,32,32,32",
        "1,2,4,8,8,16,16,16,32,32,32,32,32,32,32,32"])
    parser.add_argument("--regions", type=int, nargs="+", default=[2, 8, 16], help="answer lengths, in 32-token regions")
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--prompt", type=int, default=60, help="question tokens (the SFT median is 59)")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--layers", type=int, default=None, help="override depth of both models, for quick local runs")
    parser.add_argument("--bf16", action="store_true", help="run both models under bf16 autocast")
    parser.add_argument("--compile", choices=("none", "default"), default="none",
                        help="torch.compile both models the same way; AR also switches to a static key/value cache")
    parser.add_argument("--interpolate", action="store_true",
                        help="interpolating tokenizer, so schedule entries need not divide the 32-token region (e.g. 3, 6, 12, 24)")
    parser.add_argument("--matched-ar", action="store_true",
                        help="also time a 264M-parameter AR (NCM's generator plus tokenizer), rows \"ar264\"")
    parser.add_argument("--out", type=Path, default=Path("runs/speed/latest"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = args.device
    if args.compile != "none":
        # NCM is called with a different shape for every level, answer length and batch size. The
        # default limit of 8 recompiles made the 9-level model fall back to uncompiled code.
        torch._dynamo.config.recompile_limit = 512
    autocast = torch.autocast(device_type=device.split(":")[0], dtype=torch.bfloat16, enabled=args.bf16)
    generator = torch.Generator().manual_seed(0)
    rows = []
    for name, shape in [("ar", {})] + ([("ar264", MATCHED_264M)] if args.matched_ar else []):
        ar = build_ar(ar_config(**{**shape, **({"num_hidden_layers": args.layers} if args.layers else {})})).to(device).eval()
        ar_kwargs = {}
        if args.compile != "none":
            # The standard recipe for fast AR decoding: fixed-size cache so the compiled graph is reused every token.
            ar.forward = torch.compile(ar.forward, mode=args.compile)
            ar_kwargs["cache_implementation"] = "static"
        for batch in args.batches:
            prompt = torch.randint(1, 49_152, (batch, args.prompt), generator=generator).to(device)
            for regions in args.regions:
                tokens = regions * 32
                # generate() sizes a static cache for the longest call the model has made, and every
                # token reads all of it: a short cell timed after a long one was up to 3x slow at
                # batch 512. Forgetting the earlier calls gives each cell a cache of its own size.
                ar._previous_max_cache_length = -1
                with autocast:
                    seconds = _timed(lambda: ar_answers(ar, prompt, tokens, **ar_kwargs), device, args.repeats, args.warmup)
                rows.append({"model": name, "batch": batch, "tokens": tokens, "passes": tokens, "seconds": seconds})
                print(json.dumps(rows[-1]), flush=True)
        del ar
    for text in args.schedules:
        schedule = tuple(int(n) for n in text.split(","))
        model, tokenizer = build_ncm(schedule, args.layers, device, args.interpolate)
        if args.compile != "none":
            model.forward = torch.compile(model.forward, mode=args.compile)
            tokenizer.decoder = torch.compile(tokenizer.decoder, mode=args.compile)
        for batch in args.batches:
            prompt = torch.randint(1, 49_152, (batch, args.prompt), generator=generator).to(device)
            for regions in args.regions:
                with autocast:
                    seconds = _timed(lambda: ncm_answers(model, tokenizer, prompt, regions), device, args.repeats, args.warmup)
                rows.append({"model": "ncm", "schedule": text, "levels": len(schedule), "batch": batch,
                             "tokens": regions * 32, "passes": len(schedule) + 1, "seconds": seconds,
                             "positions": regions * sum(schedule)})
                print(json.dumps(rows[-1]), flush=True)
        del model, tokenizer

    ar_time = {(r["batch"], r["tokens"]): r["seconds"] for r in rows if r["model"] == "ar"}
    wide_time = {(r["batch"], r["tokens"]): r["seconds"] for r in rows if r["model"] == "ar264"}
    for row in rows:
        if row["model"] == "ncm":
            row["speedup_vs_ar"] = ar_time[(row["batch"], row["tokens"])] / row["seconds"]
            if wide_time:
                row["speedup_vs_ar264"] = wide_time[(row["batch"], row["tokens"])] / row["seconds"]
    args.out.mkdir(parents=True, exist_ok=True)
    name = "speed" + ("_bf16" if args.bf16 else "") + ("" if args.compile == "none" else f"_compile-{args.compile}")
    (args.out / f"{name}.json").write_text(json.dumps(
        {"device": torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu", "bf16": args.bf16,
         "compile": args.compile,
         "prompt_tokens": args.prompt, "rows": rows}, indent=1))
    print(f"{'schedule':<44}{'batch':>6}{'tokens':>7}{'NCM s':>9}{'AR s':>9}{'AR/NCM':>8}")
    for row in rows:
        if row["model"] == "ncm":
            print(f"{row['schedule']:<44}{row['batch']:>6}{row['tokens']:>7}{row['seconds']:>9.3f}"
                  f"{ar_time[(row['batch'], row['tokens'])]:>9.3f}{row['speedup_vs_ar']:>8.1f}")


if __name__ == "__main__":
    main()
