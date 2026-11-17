"""AR SFT batches from the same (chat-formatted question, answer) pairs NCM's SFT uses."""

from dataclasses import dataclass

import torch

from smolncm.data.pairs import PairBatch

START_ID = 0  # same start token NCM puts in front of every question
IM_END_ID = 2  # SmolLM2's end-of-turn token: how an AR answer says it's finished
IGNORE = -100


@dataclass(frozen=True)
class ARBatch:
    input_ids: torch.Tensor  # (B, T)
    attention_mask: torch.Tensor  # (B, T)
    labels: torch.Tensor  # (B, T), IGNORE outside the answer


def ar_sft_batch(pairs: PairBatch, pad_id: int, blank_prompt: bool = False) -> ARBatch:
    """[start] question answer [im_end], graded only on the answer and im_end.

    blank_prompt drops the question, for the blank-the-prompt test."""
    rows, labels = [], []
    for row in range(pairs.canvas.shape[0]):
        prompt = [] if blank_prompt else pairs.prompt[row, : int(pairs.prompt_len[row])].tolist()
        answer = pairs.canvas[row].tolist()
        answer = answer[: answer.index(pad_id)] if pad_id in answer else answer
        rows.append([START_ID, *prompt, *answer, IM_END_ID])
        labels.append([IGNORE] * (1 + len(prompt)) + [*answer, IM_END_ID])
    width = max(len(r) for r in rows)
    input_ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    attention = torch.zeros((len(rows), width), dtype=torch.long)
    targets = torch.full((len(rows), width), IGNORE, dtype=torch.long)
    for i, (row, label) in enumerate(zip(rows, labels)):
        input_ids[i, : len(row)] = torch.tensor(row)
        attention[i, : len(row)] = 1
        targets[i, : len(label)] = torch.tensor(label)
    return ARBatch(input_ids, attention, targets)


def first_rows_within(batch: ARBatch, max_positions: int) -> ARBatch:
    """The first rows of batch whose padded size fits max_positions (always at least one row).

    Evaluation batches are sized by answer length, but every row is padded to the longest
    question plus answer, so one long question can multiply the batch far past its budget.
    """
    rows = max(1, max_positions // batch.input_ids.shape[1])
    return ARBatch(batch.input_ids[:rows], batch.attention_mask[:rows], batch.labels[:rows])
