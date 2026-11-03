"""k-means used to initialize codebooks from real data."""

import math

import torch
from torch import Tensor

from ncm_llm.tokenizer.multiscale import nearest, sample_weighted

POINTS_PER_CENTER = 16


def kmeans(points: Tensor, k: int, iters: int = 10, generator: torch.Generator | None = None) -> Tensor:
    """Cluster points (N, d) into k centers (k, d).

    Seeds with the weighted (k-means++) rule, then runs Lloyd steps. A cluster that ends
    up empty keeps its previous center; dead-entry restarts deal with it during training.
    """
    if points.shape[0] < k:
        raise ValueError(f"need at least k={k} points to initialize a codebook, got {points.shape[0]}")
    if points.shape[0] > POINTS_PER_CENTER * k:
        # 16 points per center is plenty to place them; clustering all of a large sample
        # only costs time and memory.
        pick = torch.randperm(points.shape[0], generator=generator, device=points.device)[: POINTS_PER_CENTER * k]
        points = points[pick]
    centers = _seed(points, k, generator)
    for _ in range(iters):
        ids, _ = nearest(points, centers)
        sums = torch.zeros_like(centers).index_add_(0, ids, points)
        counts = torch.bincount(ids, minlength=k).to(points.dtype)
        centers = torch.where((counts > 0)[:, None], sums / counts.clamp_min(1)[:, None], centers)
    return centers


def _seed(points: Tensor, k: int, generator: torch.Generator | None, rounds: int = 8) -> Tensor:
    # Exact k-means++ adds one center per pass over the data, which is 4,096 passes for
    # one codebook. Adding a weighted batch per pass keeps the same rule in `rounds` passes.
    first = torch.randint(points.shape[0], (1,), generator=generator)
    centers = points[first]
    per_round = max(1, math.ceil((k - 1) / rounds))
    while centers.shape[0] < k:
        _, sq_dist = nearest(points, centers)
        count = min(per_round, k - centers.shape[0])
        centers = torch.cat([centers, sample_weighted(points, sq_dist, count, generator)])
    return centers
