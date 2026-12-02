"""Answer a spread of validation questions with the NCM and AR SFT models, side by side.
A sanity check before benchmarking: are the answers sensible, and do NCM's length decisions work?

    uv run python scripts/sample_answers.py --n 20 --device cpu
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smolncm.ar.sft import IM_END_ID, START_ID  # noqa: E402
from smolncm.data.pairs import PairDataset  # noqa: E402
from smolncm.data.sources import load_text_tokenizer  # noqa: E402
from smolncm.generator.generate import GenerationSettings, generate  # noqa: E402
from smolncm.generator.train import load_generator  # noqa: E402
from smolncm.tokenizer.checkpoint import load_tokenizer  # noqa: E402


def pick_questions(data: PairDataset, n: int, pad_id: int) -> list[tuple[list[int], list[int]]]:
    """n (question, reference answer) pairs spread evenly over answer lengths."""
    groups = sorted(data.groups, key=lambda g: g.regions)
    picks, used = [], {}
    for i in range(n):
        index = i * len(groups) // n
        group = groups[index]
        # A group can be picked twice when n exceeds the group count; take its next row then.
        row = used.get(index, 0) % len(group.canvas)
        used[index] = row + 1
        prompt = group.prompts[group.offsets[row] : group.offsets[row + 1]].tolist()
        answer = group.canvas[row].tolist()
        picks.append((prompt, answer[: answer.index(pad_id)] if pad_id in answer else answer))
    return picks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ncm", type=Path, default=Path("runs/ncm-sft/generator.pt"))
    parser.add_argument("--tokenizer", type=Path, default=Path("runs/tokenizer/tokenizer.pt"))
    parser.add_argument("--ar", type=Path, default=Path("runs/ar-sft/model"))
    parser.add_argument("--data", type=Path, default=Path("data/generator/sft/val"))
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("runs/samples/sft_val.md"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    from transformers import LlamaForCausalLM

    text = load_text_tokenizer()
    tokenizer = load_tokenizer(args.tokenizer, args.device).eval()
    ncm = load_generator(args.ncm, args.device).eval()
    ar = LlamaForCausalLM.from_pretrained(args.ar).to(args.device).eval()
    pad_id = ncm.config.pad_id
    settings = GenerationSettings(seed=args.seed)

    lines, stats = ["# NCM vs AR on validation questions", ""], []
    for i, (prompt, reference) in enumerate(pick_questions(PairDataset(args.data), args.n, pad_id)):
        start = time.perf_counter()
        out = generate(ncm, tokenizer, prompt, settings)
        ncm_s = time.perf_counter() - start
        start = time.perf_counter()
        with torch.no_grad():
            ar_ids = torch.tensor([[START_ID, *prompt]], device=args.device)
            # Mask given outright, as in bench.ar_answer: otherwise the start token (ID 0, like PAD) is hidden.
            ids = ar.generate(ar_ids, attention_mask=torch.ones_like(ar_ids), max_new_tokens=512, do_sample=False,
                              eos_token_id=IM_END_ID, pad_token_id=pad_id)[0, len(prompt) + 1 :].tolist()
        ar_s = time.perf_counter() - start
        ar_answer = ids[: ids.index(IM_END_ID)] if IM_END_ID in ids else ids
        needed = -(-len(reference) // 32)
        stats.append((needed, out.level0_regions, out.regions, out.more_fired, len(out.tokens), len(ar_answer)))
        lines += [
            f"## {i + 1}. reference {len(reference)} tokens ({needed} regions)",
            f"**Question:** {text.decode(prompt).split('user', 1)[-1].split('<|im_end|>')[0].strip()}",
            "",
            f"**NCM** (level 0 asked {out.level0_regions} regions, kept {out.regions}, MORE fired {out.more_fired}x, "
            f"{len(out.tokens)} tokens, {out.generator_passes} passes, {ncm_s:.1f}s):",
            text.decode(out.tokens), "",
            f"**AR** ({len(ar_answer)} tokens, {ar_s:.1f}s):", text.decode(ar_answer), "",
            f"**Reference:** {text.decode(reference)}", "", "---", "",
        ]
        print(f"{i + 1:2d}/{args.n}  need {needed:2d}  NCM asked {out.level0_regions:2d} kept {out.regions:2d} "
              f"more {out.more_fired}  | NCM {len(out.tokens):3d} tok {ncm_s:5.1f}s  AR {len(ar_answer):3d} tok {ar_s:5.1f}s", flush=True)

    s = np.array(stats)
    summary = (f"regions needed vs level 0's ask: mean {s[:, 0].mean():.1f} vs {s[:, 1].mean():.1f}, "
               f"kept {s[:, 2].mean():.1f}; MORE fired on {int((s[:, 3] > 0).sum())}/{len(s)}; "
               f"answer tokens NCM {s[:, 4].mean():.0f} / AR {s[:, 5].mean():.0f} / reference {(s[:, 0] * 32).mean():.0f} (upper bound)")
    lines[1:1] = [summary, ""]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines))
    print(summary, f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
