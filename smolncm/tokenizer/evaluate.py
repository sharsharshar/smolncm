"""The tokenizer acceptance evaluations (DESIGN.md, acceptance check)."""

from collections.abc import Sequence

import torch
from torch import Tensor

from smolncm.tokenizer.model import NCMTokenizer


def end_positions(tokens: Tensor, pad_id: int) -> Tensor:
    """Index of the first PAD in each row (B, L) -> (B,); L when a row has no PAD."""
    is_pad = tokens == pad_id
    length = tokens.shape[1]
    first = torch.where(is_pad, torch.arange(length, device=tokens.device), length)
    return first.min(dim=1).values


@torch.no_grad()
def evaluate(model: NCMTokenizer, batches: Sequence[Tensor]) -> dict:
    """Accuracy after 1..K levels, whole-sequence and end-marker accuracy, codebook usage."""
    config = model.config
    was_training = model.training
    model.eval()
    levels = config.num_levels
    correct = [0] * levels
    positions = exact = ends = sequences = 0
    usage = [torch.zeros(size, device=batches[0].device) for size in config.codebook_sizes]
    for tokens in batches:
        ids = model.encode(tokens)
        for level, level_ids in enumerate(ids):
            usage[level] += torch.bincount(level_ids.reshape(-1), minlength=config.codebook_sizes[level])
        for used in range(1, levels + 1):
            predicted = model.decode(ids[:used]).argmax(dim=-1)
            correct[used - 1] += int((predicted == tokens).sum())
        # `predicted` is now the full-depth reconstruction.
        exact += int((predicted == tokens).all(dim=1).sum())
        ends += int((end_positions(predicted, config.pad_id) == end_positions(tokens, config.pad_id)).sum())
        positions += tokens.numel()
        sequences += tokens.shape[0]
    model.train(was_training)
    return {
        "accuracy_by_levels": [c / positions for c in correct],
        "sequence_exact": exact / sequences,
        "end_accuracy": ends / sequences,
        "coverage": [float((u > 0).float().mean()) for u in usage],
        "effective_usage": [_effective_usage(u) for u in usage],
    }


def _effective_usage(counts: Tensor) -> float:
    # exp(entropy) / K: 1.0 when every entry is used equally, near 0 when a few dominate.
    probs = counts / counts.sum()
    entropy = -(probs[probs > 0] * probs[probs > 0].log()).sum()
    return float(entropy.exp() / counts.numel())
