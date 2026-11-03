"""Pure tensor operations behind multiscale residual quantization.

Shape letters: B = batch, L = positions, n = positions at one level, d = vector size,
K = codebook entries, N = number of points.
"""

import torch
from torch import Tensor

NEAREST_CHUNK = 32_768  # points per distance table in nearest()


def shrink(x: Tensor, group: int) -> Tensor:
    """Average each run of `group` consecutive positions: (B, L, d) -> (B, L // group, d).

    Runs never straddle a region boundary because group divides the region size. That
    keeps every code region-local, which is what lets a BLANK region be dropped without
    changing the regions before it.
    """
    batch, length, dim = x.shape
    return x.reshape(batch, length // group, group, dim).mean(dim=2)


def expand(x: Tensor, group: int) -> Tensor:
    """Copy each position back over the `group` positions it covers: (B, n, d) -> (B, n * group, d)."""
    return x.repeat_interleave(group, dim=1)


def nearest(x: Tensor, codebook: Tensor) -> tuple[Tensor, Tensor]:
    """Snap each vector in x (..., d) to its closest entry of codebook (K, d).

    Returns the chosen entry IDs (...) and the squared distance to that entry (...).
    """
    flat = x.reshape(-1, x.shape[-1])
    entry_norms = codebook.pow(2).sum(dim=1)
    ids, sq_dist = [], []
    # In chunks: a full (points x entries) table for half a million points against 4,096
    # entries would be 8 GB on its own.
    for start in range(0, flat.shape[0], NEAREST_CHUNK):
        part = flat[start : start + NEAREST_CHUNK]
        squared = part.pow(2).sum(dim=1, keepdim=True) - 2 * part @ codebook.T + entry_norms
        part_dist, part_ids = squared.min(dim=1)
        ids.append(part_ids)
        sq_dist.append(part_dist)
    ids, sq_dist = torch.cat(ids), torch.cat(sq_dist)
    # The expanded form can dip slightly below zero from rounding; distances cannot.
    return ids.reshape(x.shape[:-1]), sq_dist.clamp_min(0).reshape(x.shape[:-1])


def sample_weighted(points: Tensor, weights: Tensor, n: int, generator: torch.Generator | None = None) -> Tensor:
    """Draw n rows of points (N, d), each with probability proportional to its weight.

    This is the k-means++ rule: with weights = squared distance to the nearest existing
    entry, badly described areas get most of the picks, but not every pick goes to the
    single farthest outlier.
    """
    total = weights.sum()
    probs = weights / total if total > 0 else torch.full_like(weights, 1.0 / weights.numel())
    replacement = n > int((probs > 0).sum())
    idx = torch.multinomial(probs, n, replacement=replacement, generator=generator)
    return points[idx]
