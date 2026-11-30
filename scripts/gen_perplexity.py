"""Generative perplexity of saved answers under an outside language model (the NCM paper's fluency
metric, GPT-2 large by default): how surprising each answer's text is to a model that wrote none of
them. Low is fluent; the reference answers give the anchor.

    python scripts/gen_perplexity.py name=runs/x/answers.jsonl:ncm other=runs/y/answers.jsonl:ar --out ppl.json

Each argument is name=path:model. "reference" as the model scores the reference answers in that file.
Reports the mean per-answer loss, its perplexity, and the perplexity over all tokens pooled.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch


@torch.no_grad()
def losses(texts: list[str], tokenizer, model, device: str, limit: int, batch: int = 16) -> list[tuple[float, int]]:
    """(summed token loss, tokens scored) per text; the first token has no context and is not scored."""
    out = []
    for start in range(0, len(texts), batch):
        enc = tokenizer(texts[start : start + batch], return_tensors="pt", padding=True, truncation=True, max_length=limit).to(device)
        logits = model(**enc).logits[:, :-1].float()
        targets, mask = enc.input_ids[:, 1:], enc.attention_mask[:, 1:].bool()
        nll = torch.nn.functional.cross_entropy(logits.transpose(1, 2), targets, reduction="none")
        out += [(float((row * m).sum()), int(m.sum())) for row, m in zip(nll, mask)]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sets", nargs="+", help="name=answers.jsonl:model")
    parser.add_argument("--scorer", default="gpt2-large")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.scorer)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(args.scorer).to(args.device).eval()
    report = {}
    for item in args.sets:
        name, source = item.split("=", 1)
        path, which = source.rsplit(":", 1)
        rows = [json.loads(line) for line in open(path)]
        if which == "reference":
            seen, texts = set(), []
            for r in sorted(rows, key=lambda r: r["question_id"]):
                if r["question_id"] not in seen:
                    seen.add(r["question_id"])
                    texts.append(r["reference"])
        else:
            texts = [r["text"] for r in sorted(rows, key=lambda r: r["question_id"]) if r["model"] == which]
        scored = [(s, n) for s, n in losses([t for t in texts if t.strip()], tokenizer, model, args.device, args.max_tokens) if n > 0]
        per_answer = [s / n for s, n in scored]
        pooled = sum(s for s, _ in scored) / sum(n for _, n in scored)
        report[name] = {"answers": len(texts), "scored": len(scored), "mean_loss": float(np.mean(per_answer)),
                        "perplexity": math.exp(float(np.mean(per_answer))), "median_perplexity": math.exp(float(np.median(per_answer))),
                        "pooled_perplexity": math.exp(pooled)}
        r = report[name]
        print(f"{name:<24} n={r['scored']:<5} perplexity {r['perplexity']:.1f}  median {r['median_perplexity']:.1f}  pooled {r['pooled_perplexity']:.1f}", flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"scorer": args.scorer, "sets": report}, indent=1))


if __name__ == "__main__":
    main()
