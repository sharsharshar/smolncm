"""Head-to-head LLM judge (and BERTScore) for saved benchmark answers.

    python scripts/judge_answers.py --x runs/eval1500/ncm1b-vs-ar1b/answers.jsonl --x-model ncm \
        --y runs/eval1500/ncm1b-vs-ar1b/answers.jsonl --y-model ar --out runs/judge/ncm1b-vs-ar1b --bertscore

An open-weights instruct model reads the request, the reference and two answers and is asked
which is better. Each pair is judged in both orders and the probabilities of "A" and "B" are
averaged, which cancels the judge's lean toward one position. ROUGE-L charges little for
repetition or a wrong fact phrased like the reference; a judge charges for both.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smolncm.bench import bootstrap_interval  # noqa: E402

SYSTEM = ("You compare two answers to a user's request. A reference answer is given as a guide to what a good answer "
          "contains, not as the only correct wording. Prefer the answer that is more correct, more helpful and easier "
          "to read; repetition, rambling and broken sentences count against an answer. Reply with one letter.")
LIMIT = 3000  # characters kept per field; the AR's looping answers can run to the 512-token cap


def _clean(question: str) -> str:
    q = question.strip()
    q = q[len("user"):].strip() if q.startswith("user") else q
    return q[: -len("assistant")].strip() if q.endswith("assistant") else q


def pair_rows(x_rows: list[dict], y_rows: list[dict], x_model: str, y_model: str) -> list[dict]:
    """One entry per question both models answered, in question order."""
    ys = {r["question_id"]: r for r in y_rows if r["model"] == y_model}
    return [{"question_id": r["question_id"], "question": r["question"], "reference": r["reference"],
             "x": r["text"], "y": ys[r["question_id"]]["text"]}
            for r in sorted(x_rows, key=lambda r: r["question_id"]) if r["model"] == x_model and r["question_id"] in ys]


def win_rate(verdicts: list[tuple[float, float]]) -> dict:
    """verdicts: per question, P(x better) when x is shown first and when it is shown second."""
    mean = [(a + b) / 2 for a, b in verdicts]
    x_wins = np.mean([a > 0.5 and b > 0.5 for a, b in verdicts])
    y_wins = np.mean([a < 0.5 and b < 0.5 for a, b in verdicts])
    return {"n": len(verdicts), "x_preferred": float(np.mean(mean)), "x_preferred_95": bootstrap_interval(mean),
            "x_wins": float(x_wins), "y_wins": float(y_wins), "split": float(1 - x_wins - y_wins),
            "first_position_bias": float(np.mean([a - b for a, b in verdicts]))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--x", type=Path, required=True)
    parser.add_argument("--x-model", default="ncm")
    parser.add_argument("--y", type=Path, required=True)
    parser.add_argument("--y-model", default="ar")
    parser.add_argument("--judge", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--bertscore", action="store_true", help="also BERTScore F1 of each model against the reference")
    parser.add_argument("--n", type=int, default=None, help="first n questions only")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    load = lambda p: [json.loads(line) for line in p.open()]  # noqa: E731
    pairs = pair_rows(load(args.x), load(args.y), args.x_model, args.y_model)[: args.n]
    tok = AutoTokenizer.from_pretrained(args.judge)
    judge = AutoModelForCausalLM.from_pretrained(args.judge, torch_dtype=torch.bfloat16).to("cuda").eval()
    letters = [tok.encode(c, add_special_tokens=False)[0] for c in ("A", "B")]

    @torch.no_grad()
    def p_first(p: dict, a: str, b: str) -> float:
        user = (f"Request:\n{_clean(p['question'])[:LIMIT]}\n\nReference answer:\n{p['reference'][:LIMIT]}\n\n"
                f"Answer A:\n{a[:LIMIT]}\n\nAnswer B:\n{b[:LIMIT]}\n\nWhich answer is better? Reply with A or B.")
        # Template to text, then tokenize: what apply_chat_template returns for tensors differs across versions.
        text = tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                                       add_generation_prompt=True, tokenize=False)
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
        logits = judge(ids).logits[0, -1, letters].float()
        return float(logits.softmax(-1)[0])

    args.out.mkdir(parents=True, exist_ok=True)
    verdicts = []
    with (args.out / "verdicts.jsonl").open("w") as f:
        for i, p in enumerate(pairs):
            v = (p_first(p, p["x"], p["y"]), 1 - p_first(p, p["y"], p["x"]))
            verdicts.append(v)
            f.write(json.dumps({"question_id": p["question_id"], "x_first": v[0], "x_second": v[1]}) + "\n")
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(pairs)}  {args.x_model} preferred {np.mean([(a + b) / 2 for a, b in verdicts]):.3f}", flush=True)
    report = {"judge": args.judge, "x": f"{args.x}:{args.x_model}", "y": f"{args.y}:{args.y_model}", **win_rate(verdicts)}

    if args.bertscore:
        del judge
        torch.cuda.empty_cache()
        from bert_score import score

        refs = [p["reference"] for p in pairs]
        for name in ("x", "y"):
            _, _, f1 = score([p[name] or "." for p in pairs], refs, lang="en", rescale_with_baseline=True, batch_size=32)
            report[f"bertscore_{name}"] = float(f1.mean())
            report[f"bertscore_{name}_95"] = bootstrap_interval(f1.tolist())
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
