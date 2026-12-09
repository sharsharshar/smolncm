"""Benchmark NCM against the AR baseline on validation questions.

    uv run python scripts/benchmark.py --n 500 --device cuda --out runs/bench/v1

Writes answers.jsonl (one row per answer, for later judging) and summary.json: per-model ROUGE-L,
length fit, MORE/BLANK behaviour, and time and forward passes per answer, overall and by the
reference answer's length in regions.
"""

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smolncm.bench import Answer, ncm_answer, oracle_settings, regions_needed, rouge_l, summarize, timed_ar_answer  # noqa: E402
from smolncm.data.pairs import PairDataset  # noqa: E402
from smolncm.data.sources import load_text_tokenizer  # noqa: E402
from smolncm.generator.generate import GenerationSettings  # noqa: E402
from smolncm.generator.train import load_generator  # noqa: E402
from smolncm.tokenizer.checkpoint import load_tokenizer  # noqa: E402


def sample_questions(data: PairDataset, n: int, pad_id: int, seed: int) -> list[tuple[list[int], list[int]]]:
    """n random (question, reference answer) pairs, every row equally likely."""
    rows = [(g, r) for g in data.groups for r in range(len(g.canvas))]
    picks = np.random.default_rng(seed).choice(len(rows), size=min(n, len(rows)), replace=False)
    out = []
    for i in sorted(picks):
        group, row = rows[i]
        answer = group.canvas[row].tolist()
        out.append((group.prompts[group.offsets[row] : group.offsets[row + 1]].tolist(),
                    answer[: answer.index(pad_id)] if pad_id in answer else answer))
    return out


def by_length(answers: list[Answer], region_size: int) -> dict:
    """Mean seconds and passes per model, grouped by the reference's region count."""
    table = {}
    for a in answers:
        key = str(regions_needed(a.reference_tokens, region_size))
        table.setdefault(key, {}).setdefault(a.model, []).append((a.seconds, a.passes))
    return {k: {m: {"n": len(v), "seconds": float(np.mean([s for s, _ in v])), "passes": float(np.mean([p for _, p in v]))}
                for m, v in models.items()} for k, models in sorted(table.items(), key=lambda kv: int(kv[0]))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ncm", type=Path, default=Path("runs/ncm-sft/generator.pt"))
    parser.add_argument("--tokenizer", type=Path, default=Path("runs/tokenizer/tokenizer.pt"))
    parser.add_argument("--ar", type=Path, default=Path("runs/ar-sft/model"))
    parser.add_argument("--data", type=Path, default=Path("data/generator/sft/val"))
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--percentile", type=float, default=0.7, help="level 0's point used as canvas size")
    parser.add_argument("--temperatures", default=None,
                        help="NCM sampling temperature for the first levels, e.g. 0.5,0.5,0.5; later levels are "
                             "greedy. Default: the generator's own (1.0, 0.8, 0.5, then greedy)")
    parser.add_argument("--guidance", type=float, default=1.0,
                        help="NCM classifier-free guidance strength; 1.0 is off, above it costs a second pass per level")
    parser.add_argument("--candidates", type=int, default=1,
                        help="NCM answers written per question; the one the others agree with most is kept")
    parser.add_argument("--oracle-length", action="store_true",
                        help="NCM: replace level 0 with the reference's true region count (MORE off), to measure "
                             "what a perfect length guess is worth")
    parser.add_argument("--oracle-levels", type=int, default=0,
                        help="NCM diagnostic: give the first K levels the reference's own codes (and so its true "
                             "length) and generate only the rest, to see which levels decide the answer")
    parser.add_argument("--by-region", action="store_true",
                        help="NCM: write one region at a time (region-autoregressive baseline, trained on "
                             "scripts/prepare_region_ar.py data)")
    parser.add_argument("--levels", type=int, default=None,
                        help="NCM: run only the first N levels and decode from there (a shorter schedule, untrained)")
    parser.add_argument("--end-detector", type=Path, default=None,
                        help="NCM: cut each answer after the region this end detector picks (scripts/end_detector.py)")
    parser.add_argument("--causal-decoder", type=Path, default=None,
                        help="NCM: write the words with this left-to-right decoder (scripts/train_causal_decoder.py) "
                             "from the canvas after --levels levels, in place of the tokenizer's own decoder")
    parser.add_argument("--no-second-trim", action="store_true",
                        help="NCM with a trim level: switch its cut off (the same model, only level 1 trims)")
    parser.add_argument("--pad-stop", choices=("sample", "map"), default="sample",
                        help="NCM pad_regions models: each region decides padding alone, or one most likely end point")
    parser.add_argument("--two-step-select", choices=("alternate", "mean_field", "confidence"), default="alternate",
                        help="NCM two-step levels: choose every other position first, the Mean-Field half per region, "
                             "or the half of each region whose picks are most probable")
    parser.add_argument("--soft-decisions", action="store_true",
                        help="NCM: each level adds its codebook mixture to the canvas instead of the picked code")
    parser.add_argument("--soft-temperature", type=float, default=1.0,
                        help="NCM soft-decision mixture temperature, separate from --temperatures")
    parser.add_argument("--frequency-penalty", type=float, default=0.0,
                        help="NCM word picker: logit cost per use of a word past its allowance (reference: 2.0 xsum, "
                             "11.5 lm1b, both with an allowance)")
    parser.add_argument("--frequency-deficit", type=float, default=0.0,
                        help="NCM word picker: boost for words under their allowance; needs --frequency-penalty and "
                             "--frequency-allowance (reference: 1.0 xsum, 2.0 lm1b)")
    parser.add_argument("--adjacency-penalty", default="",
                        help="NCM word picker: strength[,window[,decay]] cost on recent words (reference: 5,4,0.5 "
                             "xsum, 10,4,0.5 lm1b)")
    parser.add_argument("--frequency-allowance", type=Path, default=None,
                        help="NCM word picker: pair dataset (e.g. data/generator/sft/train) whose canvas words, "
                             "PAD included, give each word's expected share; without it every use is penalized")
    parser.add_argument("--models", default="ncm,ar",
                        help="which models to answer with; one alone skips the other's answers (AR's take ~10 s each)")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="AR limit; NCM's max is max_regions x region")
    parser.add_argument("--ar-repetition-penalty", type=float, default=1.0, help="AR loop guard (1.0: off)")
    parser.add_argument("--ar-no-repeat-ngram", type=int, default=0, help="AR loop guard: n-grams never repeated (0: off)")
    parser.add_argument("--ar-temperature", type=float, default=0.0,
                        help="AR decoding: 0 is greedy (default); above 0 samples, seeded by the question id")
    parser.add_argument("--ar-top-p", type=float, default=1.0, help="AR nucleus sampling share, with --ar-temperature")
    parser.add_argument("--warmup", type=int, default=3, help="untimed answers first (kernels, caches)")
    parser.add_argument("--out", type=Path, default=Path("runs/bench/latest"))
    parser.add_argument("--shard", default="0/1",
                        help="i/k: answer only questions whose id is i mod k, so k processes can share one GPU "
                             "(question ids and seeds stay those of the full run)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    shard, shards = (int(v) for v in args.shard.split("/"))
    guards = dict(repetition_penalty=args.ar_repetition_penalty, no_repeat_ngram=args.ar_no_repeat_ngram,
                  temperature=args.ar_temperature, top_p=args.ar_top_p)

    from transformers import LlamaForCausalLM

    models = set(args.models.split(","))
    text = load_text_tokenizer()
    tokenizer = load_tokenizer(args.tokenizer, args.device).eval()
    # NCM's config still sets the question sample (pad id) and the length buckets when only AR runs.
    ncm = load_generator(args.ncm, args.device).eval()
    ar = LlamaForCausalLM.from_pretrained(args.ar).to(args.device).eval() if "ar" in models else None
    pad_id, region = ncm.config.pad_id, ncm.config.region_size
    questions = sample_questions(PairDataset(args.data), args.n, pad_id, args.seed)
    temperatures = None
    if args.temperatures is not None:
        first = [float(t) for t in args.temperatures.split(",")]
        temperatures = tuple(first + [0.0] * ncm.config.num_levels)[: ncm.config.num_levels]
    allowance = None
    if args.frequency_allowance is not None:
        counts = sum(np.bincount(g.canvas.reshape(-1), minlength=ncm.config.vocab_size)
                     for g in PairDataset(args.frequency_allowance).groups)
        allowance = torch.tensor(counts / counts.sum(), dtype=torch.float64, device=args.device)
    picker = dict(soft_decisions=args.soft_decisions, soft_temperature=args.soft_temperature,
                  frequency_penalty=args.frequency_penalty, frequency_deficit=args.frequency_deficit,
                  adjacency_penalty=tuple(float(v) for v in args.adjacency_penalty.split(",") if v),
                  frequency_allowance=allowance, by_region=args.by_region, levels=args.levels,
                  two_step_select=args.two_step_select, pad_stop=args.pad_stop, second_trim=not args.no_second_trim)
    if args.end_detector is not None:
        from smolncm.generator.end_detector import load_end_detector

        picker["end_detector"] = load_end_detector(args.end_detector, args.device)
    if args.causal_decoder is not None:
        from smolncm.tokenizer.causal_decoder import load_causal_decoder

        picker["causal_decoder"] = load_causal_decoder(args.causal_decoder, args.device)
    for prompt, _ in questions[: args.warmup]:
        if "ncm" in models:
            ncm_answer(ncm, tokenizer, prompt, GenerationSettings(percentile=args.percentile, temperatures=temperatures, guidance=args.guidance, candidates=args.candidates, seed=0, **picker), args.device)
        if ar is not None:
            timed_ar_answer(ar, prompt, 32, args.device)

    args.out.mkdir(parents=True, exist_ok=True)
    answers = []
    with (args.out / "answers.jsonl").open("w") as rows:
        for qid, (prompt, reference) in enumerate(questions):
            if qid % shards != shard:
                continue
            ref_text = text.decode(reference)
            settings = GenerationSettings(percentile=args.percentile, temperatures=temperatures, guidance=args.guidance, candidates=args.candidates, seed=qid, **picker)
            if args.oracle_length:
                settings = oracle_settings(settings, len(reference), region, ncm.config.max_regions)
            if args.oracle_levels:
                # The reference padded to whole regions, encoded as in training.
                padded = reference + [pad_id] * (regions_needed(len(reference), region) * region - len(reference))
                true = tokenizer.encode(torch.tensor([padded], device=args.device))
                settings = replace(settings, oracle_ids=tuple(true[: args.oracle_levels]))
            pair = []
            if "ncm" in models:
                gen, seconds = ncm_answer(ncm, tokenizer, prompt, settings, args.device)
                ncm_text = text.decode(gen.tokens)
                pair.append(Answer("ncm", qid, ncm_text, len(reference), len(gen.tokens), seconds,
                                   gen.generator_passes + gen.decoder_steps,
                                   rouge_l(ncm_text, ref_text), gen.regions, gen.level0_regions, gen.more_fired,
                                   late_trimmed=gen.late_trimmed))
            if ar is not None:
                ar_tokens, passes, hit_limit, ar_seconds = timed_ar_answer(ar, prompt, args.max_new_tokens, args.device, seed=qid, **guards)
                ar_text = text.decode(ar_tokens)
                pair.append(Answer("ar", qid, ar_text, len(reference), len(ar_tokens), ar_seconds, passes,
                                   rouge_l(ar_text, ref_text), hit_limit=hit_limit))
            for a in pair:
                rows.write(json.dumps({**asdict(a), "question": text.decode(prompt), "reference": ref_text}) + "\n")
            answers += pair
            done = len({a.question_id for a in answers})
            if done % 25 == 0 or qid + shards >= len(questions):
                s = summarize(answers, region)
                print(f"{done}/{len(range(shard, len(questions), shards))}  " + "  ".join(
                    f"{m} ROUGE-L {v['rouge_l']:.3f} s/answer {v['mean_seconds']:.2f}" for m, v in s.items()), flush=True)

    summary = {"settings": {k: str(v) for k, v in vars(args).items()}, "device": torch.cuda.get_device_name()
               if args.device.startswith("cuda") else "cpu", "models": summarize(answers, region),
               "by_reference_regions": by_length(answers, region)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["models"], indent=1), f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
