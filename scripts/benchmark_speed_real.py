"""Time NCM and the AR baseline on real validation questions, at several batch sizes.

    uv run python scripts/benchmark_speed_real.py --tokenizer runs/tokenizer/tokenizer.pt \
        --ncm plain=runs/a/generator.pt distilled=runs/b/generator.pt --ar ar1b=runs/ar/model \
        --levels 12 --batches 1 8 32 64 --bf16 --compile-ar --matched-ar ar1b --out runs/speed-real

benchmark_speed.py times fixed answer lengths with random weights. This is the other half: trained
models on the benchmark's own questions, each stopping where it chooses (level 0, BLANK and MORE
for NCM, im_end for the AR). Questions go in whole batches, in dataset order (sorted by reference
length) or with --shuffle in random order, which is the one to report; a batch returns when its
longest answer is done, so an answer waits for its batch. Reported per model and batch size:
seconds per batch, milliseconds per answer (time / answers), answers and answer tokens per second,
and ROUGE-L as a check that batching did not change the answers.

--compile-ar compiles the AR on a static key/value cache, the same recipe as benchmark_speed.py;
prompts are padded on the left to a multiple of --pad-to so the compiled model sees few shapes, the
first batch of every shape runs untimed until nothing new compiles, and compiles_while_timed counts
any compile that still landed in a timed batch. NCM runs uncompiled here (its canvas changes shape
with every level, answer and batch), so its times are an upper bound; benchmark_speed.py gives both
models compiled at fixed sizes.

--matched-ar NAME also times a 264M-parameter AR (NCM's generator plus tokenizer) with random
weights, on the same prompts and for exactly as many steps as AR NAME took: an estimate of what a
parameter-matched AR would cost, not a trained model.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark import sample_questions  # noqa: E402

from smolncm.ar.model import MATCHED_264M, ar_config, build_ar  # noqa: E402
from smolncm.bench import ar_answers_batch, ar_batch_inputs, rouge_l  # noqa: E402
from smolncm.data.pairs import PairDataset  # noqa: E402
from smolncm.data.sources import load_text_tokenizer  # noqa: E402
from smolncm.generator.batched import generate_batch  # noqa: E402
from smolncm.generator.generate import GenerationSettings  # noqa: E402
from smolncm.generator.train import load_generator  # noqa: E402
from smolncm.tokenizer.checkpoint import load_tokenizer  # noqa: E402


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def whole_batches(order: list[int], batch: int) -> list[list[int]]:
    """Question indices in the given order, whole batches only: a short last batch would be one more
    shape to compile and would not be the batch size it is reported under."""
    return [order[start : start + batch] for start in range(0, len(order) - batch + 1, batch)]


def question_order(n: int, shuffle: bool, seed: int) -> list[int]:
    """The validation sample is sorted by reference length (the data is stored by region count), so
    batches in that order hold answers of one length, which no server could arrange. Shuffled, a
    batch holds the mix of lengths that real traffic would."""
    return np.random.default_rng(seed).permutation(n).tolist() if shuffle else list(range(n))


def summarize(rows: list[dict]) -> dict:
    """Totals for one model at one batch size from its per-batch rows."""
    seconds = np.array([r["seconds"] for r in rows])
    answers = sum(r["answers"] for r in rows)
    tokens = sum(r["answer_tokens"] for r in rows)
    return {
        "batches": len(rows), "answers": answers, "seconds": float(seconds.sum()),
        "batch_ms_mean": float(seconds.mean() * 1000), "batch_ms_median": float(np.median(seconds) * 1000),
        "batch_ms_p90": float(np.quantile(seconds, 0.9) * 1000),
        "ms_per_answer": float(seconds.sum() / answers * 1000),
        "answers_per_s": float(answers / seconds.sum()), "answer_tokens_per_s": float(tokens / seconds.sum()),
        "mean_answer_tokens": tokens / answers,
    }


class _StopAfter:
    """Stops generate() a fixed number of new tokens after the prompt, to replay another model's
    step counts on a model that would not stop there itself."""

    def __init__(self, width: int, steps: int) -> None:
        self.end = width + steps

    def __call__(self, input_ids, scores, **kwargs):
        return torch.full((input_ids.shape[0],), input_ids.shape[1] >= self.end, dtype=torch.bool, device=input_ids.device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ncm", nargs="*", default=[], help="name=generator.pt, one per NCM model")
    parser.add_argument("--ar", nargs="*", default=[], help="name=model directory, one per AR model")
    parser.add_argument("--matched-ar", default=None, help="AR name whose step counts the 264M random-weight AR replays")
    parser.add_argument("--matched-n", type=int, default=320, help="questions the matched AR replays, from the first")
    parser.add_argument("--tokenizer", type=Path, default=Path("runs/tokenizer/tokenizer.pt"))
    parser.add_argument("--data", type=Path, default=Path("data/generator/sft/val"))
    parser.add_argument("--n", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shuffle", action="store_true",
                        help="batch the questions in random order (seed --seed) instead of sorted by reference length")
    parser.add_argument("--levels", type=int, default=None, help="NCM: stop after this many levels")
    parser.add_argument("--percentile", type=float, default=0.7)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32, 64])
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--pad-to", type=int, default=128, help="AR: prompt widths are rounded up to a multiple of this")
    parser.add_argument("--warmup", type=int, default=3, help="NCM: untimed batches first (the AR runs one of every prompt width)")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--compile-ar", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("runs/speed-real/latest"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    from transformers import LlamaForCausalLM, StoppingCriteriaList

    device = args.device
    text = load_text_tokenizer()
    tokenizer = load_tokenizer(args.tokenizer, device).eval()
    autocast = torch.autocast(device_type=device.split(":")[0], dtype=torch.bfloat16, enabled=args.bf16)
    args.out.mkdir(parents=True, exist_ok=True)
    summary, steps_taken, compiled = [], {}, {}
    questions = None

    def record(name: str, kind: str, batch: int, rows: list[dict], answers: list[dict]) -> None:
        # compiles_while_timed must be 0 for the times to be decode time alone.
        stats = {"model": name, "kind": kind, "batch": batch, **summarize(rows), "compiles_while_timed": compiled.get((name, batch), 0)}
        if answers:
            stats |= {"rouge_l": float(np.mean([a["rouge_l"] for a in answers])),
                      "hit_limit": float(np.mean([a["hit_limit"] for a in answers]))}
            with (args.out / f"{name}-b{batch}.jsonl").open("w") as out:
                out.writelines(json.dumps(a) + "\n" for a in answers)
        (args.out / f"{name}-b{batch}.batches.json").write_text(json.dumps(rows))
        summary.append(stats)
        print(json.dumps(stats), flush=True)
        (args.out / "summary.json").write_text(json.dumps(
            {"device": torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu", "bf16": args.bf16,
             "compile_ar": args.compile_ar, "levels": args.levels, "rows": summary}, indent=1))

    def answer_row(kind: str, qid: int, tokens: list[int], passes: int, hit_limit: bool, seconds: float, regions=None) -> dict:
        prompt, reference = questions[qid]
        answer, ref_text = text.decode(tokens), text.decode(reference)
        return {"model": kind, "question_id": qid, "text": answer, "reference_tokens": len(reference), "tokens": len(tokens),
                "seconds": seconds, "passes": passes, "rouge_l": rouge_l(answer, ref_text), "regions": regions,
                "hit_limit": hit_limit, "question": text.decode(prompt), "reference": ref_text}

    for spec in args.ncm:
        name, path = spec.split("=", 1)
        model = load_generator(Path(path), device).eval()
        if questions is None:
            questions = sample_questions(PairDataset(args.data), args.n, model.config.pad_id, args.seed)
        settings = GenerationSettings(percentile=args.percentile, levels=args.levels)
        for batch in args.batches:
            chunks = whole_batches(question_order(len(questions), args.shuffle, args.seed), batch)
            with autocast:
                for chunk in chunks[: args.warmup]:
                    generate_batch(model, tokenizer, [questions[q][0] for q in chunk], settings, list(chunk))
            rows, answers = [], []
            for chunk in chunks:
                _sync(device)
                start = time.perf_counter()
                with autocast:
                    # Seeded by question id, as scripts/benchmark.py does, so the answers are that benchmark's.
                    out = generate_batch(model, tokenizer, [questions[q][0] for q in chunk], settings, list(chunk))
                _sync(device)
                seconds = time.perf_counter() - start
                rows.append({"first": chunk[0], "answers": batch, "seconds": seconds, "answer_tokens": sum(len(g.tokens) for g in out),
                             "longest": max(len(g.tokens) for g in out), "passes": max(g.generator_passes for g in out) + 1})
                answers += [answer_row("ncm", q, g.tokens, g.generator_passes + 1, False, seconds, g.regions) for q, g in zip(chunk, out)]
            record(name, "ncm", batch, rows, answers)
        del model

    if questions is None and args.ar:
        # NCM's config sets the pad id the question sample needs; without an NCM model, the tokenizer's does.
        questions = sample_questions(PairDataset(args.data), args.n, tokenizer.config.pad_id, args.seed)
    if args.compile_ar:
        torch._dynamo.config.recompile_limit = 512

    def prepare(model):
        kwargs = {}
        if args.compile_ar:
            model.forward = torch.compile(model.forward)
            kwargs["cache_implementation"] = "static"
        return model, kwargs

    def graphs() -> int:
        """Graphs compiled so far: a timed batch that raises this number paid for a compile."""
        return torch._dynamo.utils.counters["stats"]["unique_graphs"]

    def run(model, kwargs, chunk, steps: int | None = None):
        """One batch: answers that stop at im_end, or (steps given) exactly that many decode steps."""
        prompts = [questions[q][0] for q in chunk]
        # generate() sizes a static cache for the widest call the model has made, and every token
        # reads all of it; one 937-token question made every batch carry a 1,536-slot cache.
        # Forgetting the earlier calls sizes the cache for this batch's own prompts.
        model._previous_max_cache_length = -1
        with autocast:
            if steps is None:
                return ar_answers_batch(model, prompts, args.max_new_tokens, device, args.pad_to, **kwargs)
            ids, mask = ar_batch_inputs(prompts, device, args.pad_to)
            # Random weights never write im_end on cue, so the step count comes from the trained AR.
            with torch.no_grad():
                model.generate(ids, attention_mask=mask, max_new_tokens=args.max_new_tokens, eos_token_id=None, pad_token_id=0,
                               do_sample=False, stopping_criteria=StoppingCriteriaList([_StopAfter(ids.shape[1], steps)]), **kwargs)

    def warm(model, kwargs, chunks, steps: list[int] | None = None) -> None:
        """The first batch of every prompt width, start to finish and untimed, until a round compiles
        nothing new: the second call of a shape can still compile (seen on CPU), a third did not."""
        first = {}
        for i, chunk in enumerate(chunks):
            first.setdefault(ar_batch_inputs([questions[q][0] for q in chunk], device, args.pad_to)[0].shape[1], i)
        for _ in range(4):
            before = graphs()
            for i in first.values():
                run(model, kwargs, chunks[i], steps and steps[i])
            if graphs() == before:
                break

    for spec in args.ar:
        name, path = spec.split("=", 1)
        model, kwargs = prepare(LlamaForCausalLM.from_pretrained(path).to(device).eval())
        for batch in args.batches:
            chunks = whole_batches(question_order(len(questions), args.shuffle, args.seed), batch)
            warm(model, kwargs, chunks)
            rows, answers, before = [], [], graphs()
            for chunk in chunks:
                _sync(device)
                start = time.perf_counter()
                out = run(model, kwargs, chunk)
                _sync(device)
                seconds = time.perf_counter() - start
                rows.append({"first": chunk[0], "answers": batch, "seconds": seconds, "answer_tokens": sum(len(t) for t, _, _ in out),
                             "longest": max(len(t) for t, _, _ in out), "passes": max(s for _, s, _ in out)})
                answers += [answer_row("ar", q, t, s, hit, seconds) for q, (t, s, hit) in zip(chunk, out)]
            compiled[(name, batch)] = graphs() - before
            steps_taken[(name, batch)] = rows
            record(name, "ar", batch, rows, answers)
        del model

    if args.matched_ar:
        torch.manual_seed(0)
        model, kwargs = prepare(build_ar(ar_config(**MATCHED_264M)).to(device).eval())
        for batch in args.batches:
            chunks = whole_batches(question_order(len(questions), args.shuffle, args.seed), batch)[: args.matched_n // batch]
            source = steps_taken[(args.matched_ar, batch)][: len(chunks)]
            warm(model, kwargs, chunks, [r["passes"] for r in source])
            rows, before = [], graphs()
            for chunk, taken in zip(chunks, source):
                _sync(device)
                start = time.perf_counter()
                run(model, kwargs, chunk, taken["passes"])
                _sync(device)
                rows.append({**taken, "seconds": time.perf_counter() - start})
            compiled[("ar264-replay", batch)] = graphs() - before
            record("ar264-replay", "ar", batch, rows, [])
            # The trained AR on the same questions, so the two are compared like for like.
            record(f"{args.matched_ar}-first{args.matched_n}", "ar", batch, source, [])


if __name__ == "__main__":
    main()
