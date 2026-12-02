"""Sequence-level distillation: an AR teacher rewrites the answers the generator's SFT set holds.

The questions stay as they are; each answer becomes what the teacher wrote for that question.
Generation and building are separate steps so one (expensive) set of teacher answers can be
turned into several training sets.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from smolncm.ar.sft import IM_END_ID, START_ID
from smolncm.data.chunking import pad_to_regions
from smolncm.data.pairs import PairDataset, PairWriter

TeacherAnswer = tuple[list[int], bool]  # (tokens, hit the token limit)


@torch.no_grad()
def ar_answers(model, prompts: Sequence[Sequence[int]], max_new_tokens: int, device: str, temperature: float = 0.0,
               top_p: float = 1.0, seed: int | None = None) -> list[TeacherAnswer]:
    """bench.ar_answer for several prompts at once: (tokens cut at im_end, hit the token limit) each.

    The prompts must share one length. That way no row is padded, so a batched answer is the
    answer the benchmarked AR gives alone, with nothing to get wrong about masks or positions.
    """
    if len({len(p) for p in prompts}) != 1:
        raise ValueError("a batch must hold prompts of one length")
    ids = torch.tensor([[START_ID, *p] for p in prompts], device=device)
    sampling = dict(do_sample=True, temperature=temperature, top_p=top_p, top_k=0) if temperature > 0 else dict(do_sample=False)
    if temperature > 0 and seed is not None:
        torch.manual_seed(seed)
    out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens, eos_token_id=IM_END_ID,
                         pad_token_id=model.config.pad_token_id or 0, **sampling)[:, ids.shape[1]:].tolist()
    answers = []
    for row in out:
        if IM_END_ID in row:
            answers.append((row[: row.index(IM_END_ID)], False))
        else:
            # Without im_end the row ran as long as generation did; it only counts as a loop at the limit.
            answers.append((row, len(row) >= max_new_tokens))
    return answers


def same_length_batches(lengths: np.ndarray, max_rows: int, token_budget: int, max_new_tokens: int) -> list[np.ndarray]:
    """Row indices grouped into batches of one prompt length, each at most max_rows rows and
    token_budget tokens once every row has grown by max_new_tokens (what the key-value cache holds)."""
    order = np.argsort(lengths, kind="stable")
    batches, start = [], 0
    while start < len(order):
        length = int(lengths[order[start]])
        cap = max(1, min(max_rows, token_budget // (length + 1 + max_new_tokens)))
        end = start + 1
        while end < len(order) and end - start < cap and int(lengths[order[end]]) == length:
            end += 1
        batches.append(order[start:end])
        start = end
    return batches


def teacher_order(data: PairDataset) -> dict[str, np.ndarray]:
    """Every question as (group index, row, prompt length), shortest first. The order is fixed by
    the dataset alone, so a restarted or sharded run cuts it into the same chunks."""
    group = np.concatenate([np.full(len(g.canvas), i, dtype=np.int32) for i, g in enumerate(data.groups)])
    row = np.concatenate([np.arange(len(g.canvas), dtype=np.int64) for g in data.groups])
    length = np.concatenate([np.diff(g.offsets) for g in data.groups]).astype(np.int64)
    order = np.argsort(length, kind="stable")
    return {"group": group[order], "row": row[order], "length": length[order]}


def save_teacher_chunk(path: Path, group: np.ndarray, row: np.ndarray, answers: Sequence[TeacherAnswer]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    offsets = np.concatenate([[0], np.cumsum([len(t) for t, _ in answers])]).astype(np.int64)
    tokens = np.concatenate([np.asarray(t, dtype=np.uint16) for t, _ in answers]) if offsets[-1] else np.zeros(0, np.uint16)
    # Written under another name first: a chunk that exists is a chunk that is finished, which is
    # what lets an interrupted run skip it.
    partial = path.with_name(path.name + ".partial")
    with partial.open("wb") as f:
        np.savez(f, group=np.asarray(group, dtype=np.int32), row=np.asarray(row, dtype=np.int64), tokens=tokens,
                 offsets=offsets, hit_limit=np.array([h for _, h in answers], dtype=bool))
    partial.rename(path)


def load_teacher(directory: Path) -> dict[tuple[int, int], TeacherAnswer]:
    """(group index, row) -> teacher answer, from every finished chunk under directory."""
    answers: dict[tuple[int, int], TeacherAnswer] = {}
    for path in sorted(directory.glob("answers-*.npz")):
        chunk = np.load(path)
        for i, (g, r) in enumerate(zip(chunk["group"].tolist(), chunk["row"].tolist())):
            answers[(g, r)] = (chunk["tokens"][chunk["offsets"][i] : chunk["offsets"][i + 1]].tolist(), bool(chunk["hit_limit"][i]))
    return answers


def write_distilled(data: PairDataset, teacher: dict[tuple[int, int], TeacherAnswer], writer: PairWriter, pad_id: int,
                    looped: str = "reference") -> dict[str, int]:
    """Add every question of `data` to `writer` with the teacher's answer as its canvas.

    Where the teacher ran to the token limit (or wrote nothing), `looped` decides: "reference"
    keeps the dataset's own answer, "drop" leaves the question out. Returns how many pairs took
    each route.
    """
    if looped not in ("reference", "drop"):
        raise ValueError(f"looped must be 'reference' or 'drop', got {looped!r}")
    total = sum(len(g.canvas) for g in data.groups)
    missing = sum((i, r) not in teacher for i, g in enumerate(data.groups) for r in range(len(g.canvas)))
    if missing:
        raise ValueError(f"{missing} of {total} questions have no teacher answer; finish the teacher run first")
    counts = {"teacher": 0, "reference": 0, "dropped": 0}
    for i, group in enumerate(data.groups):
        for r in range(len(group.canvas)):
            tokens, hit_limit = teacher[(i, r)]
            # PAD marks where an answer ends on the canvas, so nothing the teacher wrote after one could be kept.
            tokens = tokens[: tokens.index(pad_id)] if pad_id in tokens else tokens
            prompt = group.prompts[group.offsets[r] : group.offsets[r + 1]]
            if hit_limit or not tokens:
                if looped == "drop":
                    counts["dropped"] += 1
                    continue
                writer.add(prompt, group.canvas[r])
                counts["reference"] += 1
                continue
            writer.add(prompt, pad_to_regions(tokens, writer.region_size, writer.max_regions, pad_id))
            counts["teacher"] += 1
    return counts
