"""Sequence layout: who sits where (rotary positions) and who can see whom (the mask).

One sequence is [question][level 0 position?][block for each level given]. Rules from
DESIGN.md: the question sees only itself; level 0 and every block see the question plus
their own block, and never each other.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.attention.flex_attention import BlockMask, create_block_mask

QUESTION = 0


@dataclass(frozen=True)
class Layout:
    positions: Tensor  # (B, S) float rotary positions
    segments: Tensor  # (S,) 0 = question, 1 = level 0, 2 + i = block i
    key_valid: Tensor  # (B, S) bool: positions that exist (not padding, not trimmed)
    mask: Tensor | None  # (B, S, S) bool, True where the query (row) may attend to the key; None if not built
    level0: slice | None  # where the level-0 position sits, if present
    blocks: tuple[slice, ...]  # where each block sits, in the order given


def build_layout(
    prompt_len: Tensor,
    prompt_width: int,
    with_level0: bool,
    blocks: Sequence[tuple[float, Tensor]],
    dense_mask: bool = True,
) -> Layout:
    """prompt_len (B,): real question length per example, padded to prompt_width.
    blocks: (group, valid) per block; group = tokens each position covers, valid (B, n)
    marks positions that exist. dense_mask=False skips the (B, S, S) mask, which only the
    plain attention path needs."""
    batch, device = prompt_len.shape[0], prompt_len.device
    start = prompt_len.to(torch.float32)[:, None]
    index = torch.arange(prompt_width, device=device)
    positions = [index.to(torch.float32).expand(batch, -1)]
    key_valid = [index[None] < prompt_len[:, None]]
    segment = [torch.full((prompt_width,), QUESTION, dtype=torch.long, device=device)]
    cursor, level0, slices = prompt_width, None, []
    if with_level0:
        positions.append(start)
        key_valid.append(torch.ones(batch, 1, dtype=torch.bool, device=device))
        segment.append(torch.ones(1, dtype=torch.long, device=device))
        level0, cursor = slice(cursor, cursor + 1), cursor + 1
    for number, (group, valid) in enumerate(blocks):
        count = valid.shape[1]
        # Each position sits at the middle of the answer tokens it covers (option B).
        middle = torch.arange(count, device=device, dtype=torch.float32) * group + (group - 1) / 2
        positions.append(start + middle[None])
        key_valid.append(valid.to(torch.bool))
        segment.append(torch.full((count,), 2 + number, dtype=torch.long, device=device))
        slices.append(slice(cursor, cursor + count))
        cursor += count
    segments, valid_keys = torch.cat(segment), torch.cat(key_valid, dim=1)
    mask = _dense_mask(segments, valid_keys) if dense_mask else None
    return Layout(torch.cat(positions, dim=1), segments, valid_keys, mask, level0, tuple(slices))


def _dense_mask(segments: Tensor, key_valid: Tensor) -> Tensor:
    allowed = (segments[None, :] == QUESTION) | (segments[:, None] == segments[None, :])
    mask = allowed[None] & key_valid[:, None, :]
    # Every query may see itself, so padded or trimmed rows never have nothing to attend to.
    return mask | torch.eye(len(segments), dtype=torch.bool, device=segments.device)[None]


def to_block_mask(layout: Layout) -> BlockMask:
    """The same rule as the dense mask, as a FlexAttention block mask. Blocks of the
    (S, S) grid that are entirely masked out (most of it) get skipped by the kernel."""
    segments, key_valid = layout.segments, layout.key_valid

    def mask_mod(b, h, q, kv):
        allowed = (segments[kv] == QUESTION) | (segments[q] == segments[kv])
        return (allowed & key_valid[b, kv]) | (q == kv)

    batch, length = key_valid.shape
    return create_block_mask(mask_mod, batch, None, length, length, device=segments.device)
