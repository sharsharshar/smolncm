"""Do the generator's wrong codes change the text? A check of the tokenizer side, no training.

    python scripts/code_swap.py --ncm runs/gen-sft-big/sft/generator.pt --ar runs/ar-sft-big/model \
        --n 1500 --out runs/code-swap
    python scripts/code_swap.py --summarize runs/code-swap

For each validation question the generator predicts every level from the reference's own canvas
(teacher forcing, the canvas at its true size). Then, one level at a time, the generator's picks
replace the true codes at that level while every other level keeps its true codes, and the
tokenizer's decoder writes the words. If a level's wrong codes rarely change a word, the code loss
there is spent on detail the text does not need. Two controls sit on the same wrong positions: a
random other code, and the true code's nearest neighbour in the codebook (the smallest mistake
there is). A second decode lets the later levels be encoded again around the swapped code, to see
whether they can absorb the mistake.

It also adds up the generator's cross-entropy over all levels, in nats per answer token. The
tokenizer is deterministic, so that sum is an upper bound on the generator's cost of the text
itself and can be set beside the AR's cost of the same answer (--ar).
"""

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smolncm.generator.teacher import IGNORE, GeneratorBatch, teacher_forward  # noqa: E402
from smolncm.tokenizer.multiscale import nearest  # noqa: E402

KINDS = ("model", "random", "nearest")
SWAP_KEYS = ("wrong", "wrong_real", "covered", "changed", "changed_in_span", "harmless", "changed_repaired")


@dataclass
class LevelCounts:
    positions: int = 0  # codes graded at this level
    wrong: int = 0  # the generator's pick is not the true code
    top5: int = 0  # the true code is among the generator's five most likely
    near8: int = 0  # wrong picks among the true code's 8 nearest codebook entries
    nll: float = 0.0  # summed cross-entropy, nats
    tokens: int = 0  # real answer tokens
    swaps: dict = field(default_factory=lambda: {kind: dict.fromkeys(SWAP_KEYS, 0) for kind in KINDS})

    def add(self, other: "LevelCounts") -> None:
        for name in ("positions", "wrong", "top5", "near8", "nll", "tokens"):
            setattr(self, name, getattr(self, name) + getattr(other, name))
        for kind in KINDS:
            for key in SWAP_KEYS:
                self.swaps[kind][key] += other.swaps[kind][key]


@torch.no_grad()
def swap_counts(tokenizer, answer: Tensor, ids, level: int, picks: Tensor, levels: int, real: Tensor,
                base: Tensor | None = None) -> dict:
    """answer (1, L) tokens, ids its true codes, picks (1, n) the codes put at `level`; `real`
    (1, L) marks the tokens that count. Tokens are compared with `base`, the decode of the true
    codes of the first `levels` levels, so the tokenizer's own misses are not charged to the swap."""
    quantizer, config = tokenizer.quantizer, tokenizer.config
    per, region = config.schedule[level], config.region_size
    if base is None:
        base = tokenizer.decode(ids[:levels]).argmax(dim=-1)
    swapped = [*ids[:level], picks, *ids[level + 1 : levels]]
    changed = (tokenizer.decode(swapped).argmax(dim=-1) != base) & real
    # Later levels encoded again around the swapped code, as the quantizer would have done had
    # this code been the one chosen.
    z = tokenizer.embed(answer).float()
    canvas = quantizer.canvas_from_ids(swapped[: level + 1])
    for later in range(level + 1, levels):
        again, _ = nearest(quantizer.down(later, z - canvas), quantizer.codebook(later))
        canvas = canvas + quantizer.shape(later, quantizer.up(later, F.embedding(again, quantizer.codebook(later))))
    repaired = (tokenizer.decoder(canvas).argmax(dim=-1) != base) & real
    # Each token is charged to the position whose stretch of the region it sits in.
    token = torch.arange(answer.shape[1], device=answer.device)
    owner = (token // region) * per + (token % region) * per // region
    wrong = picks[0] != ids[level][0]
    count = lambda mask: torch.zeros(len(wrong), dtype=torch.long, device=mask.device).index_add_(0, owner, mask[0].long())  # noqa: E731
    real_here, changed_here = count(real), count(changed)
    wrong_real = wrong & (real_here > 0)
    return {
        "wrong": int(wrong.sum()),
        "wrong_real": int(wrong_real.sum()),
        "covered": int(real_here[wrong].sum()),
        "changed": int(changed.sum()),
        "changed_in_span": int(changed_here[wrong].sum()),
        "harmless": int((wrong_real & (changed_here == 0)).sum()),
        "changed_repaired": int(repaired.sum()),
    }


@torch.no_grad()
def reference_batch(config, prompt: list[int], reference: list[int], device) -> GeneratorBatch:
    """One question and its reference answer on a canvas of the answer's true size."""
    regions = max(1, -(-len(reference) // config.region_size))
    answer = torch.full((1, regions * config.region_size), config.pad_id, dtype=torch.long, device=device)
    answer[0, : len(reference)] = torch.tensor(reference, device=device)
    size = torch.tensor([regions], device=device)
    return GeneratorBatch(torch.tensor([prompt], dtype=torch.long, device=device), torch.tensor([len(prompt)], device=device),
                          answer, size, size, torch.ones(1, dtype=torch.bool, device=device))


def question_counts(model, tokenizer, prompt: list[int], reference: list[int], levels: int,
                    rng: np.random.Generator) -> tuple[list[LevelCounts], float]:
    """One question: per-level counts, and the cross-entropy of the length guess (level 0)."""
    device = next(model.parameters()).device
    batch = reference_batch(model.config, prompt, reference, device)
    answer = batch.answer
    real = torch.arange(answer.shape[1], device=device)[None] < len(reference)
    output, inputs = teacher_forward(model, tokenizer, batch, corrupt=False)
    ids = tokenizer.encode(answer)
    base = tokenizer.decode(ids[:levels]).argmax(dim=-1)  # once: the decoder pass is most of the cost
    rows = []
    for level in range(levels):
        book = tokenizer.quantizer.codebook(level)
        logits, labels, true = output.level_logits[level].float(), inputs.labels[level], ids[level]
        codes = logits[..., : book.shape[0]]
        picks = codes.argmax(dim=-1)
        wrong = picks != true
        row = LevelCounts(positions=int((labels != IGNORE).sum()), wrong=int(wrong.sum()), tokens=len(reference),
                          top5=int((codes.topk(min(5, book.shape[0]), dim=-1).indices == true[..., None]).any(dim=-1).sum()),
                          nll=float(F.cross_entropy(logits[0], labels[0], ignore_index=IGNORE, reduction="sum")))
        distance = torch.cdist(book[true[0]], book)  # (n, K): from each true code to every entry
        distance.scatter_(1, true[0][:, None], float("inf"))
        closer = (distance < distance.gather(1, picks[0][:, None])).sum(dim=1)
        row.near8 = int((wrong[0] & (closer < 8)).sum())
        other = torch.from_numpy(rng.integers(0, book.shape[0] - 1, size=tuple(true.shape))).to(device)
        other = other + (other >= true)  # any code but the true one, all equally likely
        controls = {"model": picks, "random": torch.where(wrong, other, true),
                    "nearest": torch.where(wrong, distance.argmin(dim=1)[None], true)}
        for kind, chosen in controls.items():
            row.swaps[kind] = swap_counts(tokenizer, answer, ids, level, chosen, levels, real, base)
        rows.append(row)
    length_nll = float(F.cross_entropy(output.level0_logits.float(), inputs.level0_labels, reduction="sum"))
    return rows, length_nll


@torch.no_grad()
def ar_nll(ar, prompt: list[int], reference: list[int], device: str) -> float:
    """The AR's summed cross-entropy of the answer and its end token, given the question."""
    from smolncm.ar.sft import IM_END_ID, START_ID

    ids = torch.tensor([[START_ID, *prompt, *reference, IM_END_ID]], device=device)
    logits = ar(ids, attention_mask=torch.ones_like(ids)).logits[0, len(prompt) : -1].float()
    return float(F.cross_entropy(logits, ids[0, len(prompt) + 1 :], reduction="sum"))


def summarize(directory: Path) -> dict:
    rows = [json.loads(line) for path in sorted(directory.glob("rows-*.jsonl")) for line in path.open()]
    levels = len(rows[0]["levels"])
    total = [LevelCounts() for _ in range(levels)]
    for row in rows:
        for level, counts in enumerate(row["levels"]):
            total[level].add(LevelCounts(**counts))
    tokens = sum(row["tokens"] for row in rows)
    share = lambda a, b: a / b if b else None  # noqa: E731
    table = []
    for level, t in enumerate(total):
        line = {"level": level + 1, "positions": t.positions, "code_error": share(t.wrong, t.positions),
                "top5_accuracy": share(t.top5, t.positions), "wrong_near8": share(t.near8, t.wrong),
                "nats_per_token": t.nll / tokens}
        for kind in KINDS:
            s = t.swaps[kind]
            line[kind] = {"tokens_changed": share(s["changed"], tokens),
                          "changed_per_covered_token": share(s["changed_in_span"], s["covered"]),
                          "changed_outside_span": share(s["changed"] - s["changed_in_span"], tokens),
                          "harmless_wrong_codes": share(s["harmless"], s["wrong_real"]),
                          "tokens_changed_repaired": share(s["changed_repaired"], tokens)}
        table.append(line)
    summary = {"questions": len(rows), "tokens": tokens, "levels": table,
               "ncm_nats_per_token": sum(line["nats_per_token"] for line in table),
               "ncm_length_nats_per_token": sum(row["length_nll"] for row in rows) / tokens}
    if all(row.get("ar_nll") is not None for row in rows):
        summary["ar_nats_per_token"] = sum(row["ar_nll"] for row in rows) / tokens
    (directory / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summarize", type=Path, default=None, help="add up the rows-*.jsonl in this directory and stop")
    parser.add_argument("--ncm", type=Path, default=Path("runs/ncm-sft/generator.pt"))
    parser.add_argument("--tokenizer", type=Path, default=Path("runs/tokenizer/tokenizer.pt"))
    parser.add_argument("--ar", type=Path, default=None, help="also score each answer under this AR")
    parser.add_argument("--data", type=Path, default=Path("data/generator/sft/val"))
    parser.add_argument("--n", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=0, help="question sample; 0 is the benchmark's")
    parser.add_argument("--levels", type=int, default=12, help="levels run at inference")
    parser.add_argument("--shard", default="0/1", help="i/k: only questions whose id is i mod k")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads for this process (0: torch's default)")
    parser.add_argument("--out", type=Path, default=Path("runs/code-swap"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.summarize is not None:
        print(json.dumps(summarize(args.summarize), indent=1))
        return
    if args.threads:
        torch.set_num_threads(args.threads)

    from scripts.benchmark import sample_questions
    from smolncm.data.pairs import PairDataset
    from smolncm.generator.train import load_generator
    from smolncm.tokenizer.checkpoint import load_tokenizer

    tokenizer = load_tokenizer(args.tokenizer, args.device).eval()
    model = load_generator(args.ncm, args.device).eval()
    ar = None
    if args.ar is not None:
        from transformers import LlamaForCausalLM

        ar = LlamaForCausalLM.from_pretrained(args.ar).to(args.device).eval()
    questions = sample_questions(PairDataset(args.data), args.n, model.config.pad_id, args.seed)
    shard, shards = (int(v) for v in args.shard.split("/"))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / f"rows-{shard}.jsonl").open("w") as out:
        for qid, (prompt, reference) in enumerate(questions):
            if qid % shards != shard:
                continue
            # Seeded by the question, so the random control does not depend on the sharding.
            rows, length_nll = question_counts(model, tokenizer, prompt, reference, args.levels,
                                               np.random.default_rng([args.seed, qid]))
            out.write(json.dumps({"qid": qid, "tokens": len(reference), "length_nll": length_nll,
                                  "ar_nll": ar_nll(ar, prompt, reference, args.device) if ar is not None else None,
                                  "levels": [asdict(row) for row in rows]}) + "\n")
            out.flush()
            if (qid // shards) % 25 == 0:
                print(f"shard {shard}: question {qid}", flush=True)
    print(f"wrote {args.out / f'rows-{shard}.jsonl'}")


if __name__ == "__main__":
    main()
