"""Multiscale residual quantizer: the encode loop from the hand exercise, on vectors."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from smolncm.tokenizer.kmeans import kmeans
from smolncm.tokenizer.multiscale import expand, expand_regions, nearest, sample_weighted, shrink, shrink_regions

_SMOOTHING = 1e-5


def _full_precision(device: torch.device):
    # Snapping compares distances between vectors; bf16 rounding under autocast can
    # pick the wrong entry, so the quantizer always runs in fp32.
    return torch.autocast(device_type=device.type, enabled=False)


@dataclass(frozen=True)
class Encoding:
    """Result of quantizing one batch.

    ids[k]: code IDs at level k + 1, shape (B, n_k).
    contributions[k]: that level's expanded codes, shape (B, L, d). The canvas after
    level k + 1 is the sum of contributions[0..k].
    """

    ids: tuple[Tensor, ...]
    contributions: tuple[Tensor, ...]
    raw: tuple[Tensor, ...]  # contributions before the level filter (equal when it is off)


class RegionFilter(nn.Module):
    """Blend a level's expanded codes with a 3-wide convolution run inside each region.

    The NCM authors' quant_resi, kept region-local: their version reaches across neighbours,
    which here would make a region's canvas depend on the next one and break BLANK trimming.
    """

    RATIO = 0.5  # the authors' blend

    def __init__(self, dim: int, region_size: int) -> None:
        super().__init__()
        self.region_size = region_size
        self.conv = nn.Conv1d(dim, dim, kernel_size=3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        batch, length, dim = x.shape
        regions = x.reshape(batch * (length // self.region_size), self.region_size, dim).transpose(1, 2)
        filtered = self.conv(regions).transpose(1, 2).reshape(batch, length, dim)
        return (1 - self.RATIO) * x + self.RATIO * filtered


class MultiscaleQuantizer(nn.Module):
    """Per level: shrink the residual, snap to the codebook, expand, add to the canvas.

    Codebooks are buffers, not parameters: they are learned k-means style with
    moving-average updates, not by gradient descent.
    """

    def __init__(
        self,
        dim: int,
        group_sizes: Sequence[int],
        codebook_sizes: Sequence[int],
        ema_decay: float = 0.99,
        dead_fraction: float = 0.01,
        restart_every: int = 100,
        region_size: int | None = None,
        level_filter: bool = False,
        schedule: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        if len(group_sizes) != len(codebook_sizes):
            raise ValueError("need one codebook size per level")
        self.dim = dim
        self.group_sizes = tuple(group_sizes)
        # Given only by an interpolating tokenizer: positions per region at each level.
        self.schedule = tuple(schedule) if schedule else None
        self.region_size = region_size
        if self.schedule and not region_size:
            raise ValueError("interpolation needs region_size")
        self.codebook_sizes = tuple(codebook_sizes)
        self.ema_decay = ema_decay
        self.dead_fraction = dead_fraction
        self.restart_every = restart_every
        for level, size in enumerate(self.codebook_sizes):
            entries = torch.randn(size, dim) * 0.02
            self.register_buffer(f"codebook_{level}", entries)
            self.register_buffer(f"ema_sum_{level}", entries.clone())
            self.register_buffer(f"ema_count_{level}", torch.ones(size))
        self.register_buffer("updates", torch.zeros((), dtype=torch.long))
        if level_filter and not region_size:
            raise ValueError("the level filter needs region_size")
        self.filters = nn.ModuleList(RegionFilter(dim, region_size) for _ in codebook_sizes) if level_filter else None

    def down(self, level: int, x: Tensor) -> Tensor:
        """(B, L, d) at one position per token -> this level's positions."""
        if self.schedule:
            return shrink_regions(x, self.schedule[level], self.region_size)
        return shrink(x, self.group_sizes[level])

    def up(self, level: int, x: Tensor) -> Tensor:
        """This level's positions -> (B, L, d) at one position per token."""
        if self.schedule:
            return expand_regions(x, self.schedule[level], self.region_size)
        return expand(x, self.group_sizes[level])

    def shape(self, level: int, expanded: Tensor) -> Tensor:
        """A level's expanded codes as they enter the canvas: filtered when the filter is on."""
        return expanded if self.filters is None else self.filters[level](expanded)

    @property
    def num_levels(self) -> int:
        return len(self.group_sizes)

    def codebook(self, level: int) -> Tensor:
        return getattr(self, f"codebook_{level}")

    @torch.no_grad()
    def set_codebook(self, level: int, entries: Tensor) -> None:
        expected = (self.codebook_sizes[level], self.dim)
        if tuple(entries.shape) != expected:
            raise ValueError(f"level {level + 1} codebook must have shape {expected}, got {tuple(entries.shape)}")
        self.codebook(level).copy_(entries)
        getattr(self, f"ema_sum_{level}").copy_(entries)
        getattr(self, f"ema_count_{level}").fill_(1.0)

    @torch.no_grad()
    def forward(self, z: Tensor, update: bool = False) -> Encoding:
        """Quantize z (B, L, d). With update=True, also run the codebook updates and restarts."""
        with _full_precision(z.device):
            return self._encode(z.detach().float(), update)

    def _encode(self, z: Tensor, update: bool) -> Encoding:
        restart_now = update and (int(self.updates) + 1) % self.restart_every == 0
        residual, canvas = z, torch.zeros_like(z)
        ids_per_level, contributions, raw = [], [], []
        for level in range(self.num_levels):
            shrunk = self.down(level, residual)
            ids, sq_dist = nearest(shrunk, self.codebook(level))
            raw.append(self.up(level, F.embedding(ids, self.codebook(level))))
            contribution = self.shape(level, raw[-1])
            if update:
                self._update_codebook(level, shrunk, ids)
                if restart_now:
                    self._restart_dead(level, shrunk, sq_dist)
            canvas = canvas + contribution
            residual = z - canvas
            ids_per_level.append(ids)
            contributions.append(contribution)
        if update:
            self.updates += 1
        return Encoding(ids=tuple(ids_per_level), contributions=tuple(contributions), raw=tuple(raw))

    @torch.no_grad()
    def canvas_from_ids(self, ids: Sequence[Tensor]) -> Tensor:
        """Rebuild the canvas (B, L, d) from the first len(ids) levels of codes."""
        if not 1 <= len(ids) <= self.num_levels:
            raise ValueError(f"need between 1 and {self.num_levels} levels of codes, got {len(ids)}")
        with _full_precision(ids[0].device):
            return self.canvas_from_codes([F.embedding(level_ids, self.codebook(level)) for level, level_ids in enumerate(ids)])

    @torch.no_grad()
    def canvas_from_codes(self, codes: Sequence[Tensor]) -> Tensor:
        """Like canvas_from_ids, from code vectors (B, n_k, d) at each level's positions.

        Generation's soft decisions pass probability-weighted mixtures of codebook entries here.
        Expanding is linear and the level filter is affine, so a mixture's canvas equals the
        same mixture of the entries' canvases.
        """
        if not 1 <= len(codes) <= self.num_levels:
            raise ValueError(f"need between 1 and {self.num_levels} levels of codes, got {len(codes)}")
        with _full_precision(codes[0].device):
            parts = [self.shape(level, self.up(level, level_codes.float())) for level, level_codes in enumerate(codes)]
        if len({part.shape for part in parts}) != 1:
            raise ValueError("code levels describe different lengths; check the IDs come from one encoding")
        return torch.stack(parts).sum(dim=0)

    @torch.no_grad()
    def init_from_data(self, z: Tensor, iters: int = 10, generator: torch.Generator | None = None) -> None:
        """k-means initialize every codebook from embeddings z (B, L, d), level by level.

        Each level is clustered on the residual left by the already-initialized levels,
        exactly the data it will see during encoding.
        """
        z = z.detach().float()
        residual, canvas = z, torch.zeros_like(z)
        with _full_precision(z.device):
            for level in range(self.num_levels):
                shrunk = self.down(level, residual)
                centers = kmeans(shrunk.reshape(-1, self.dim), self.codebook_sizes[level], iters, generator)
                self.set_codebook(level, centers)
                ids, _ = nearest(shrunk, centers)
                canvas = canvas + self.shape(level, self.up(level, F.embedding(ids, centers)))
                residual = z - canvas

    def _update_codebook(self, level: int, shrunk: Tensor, ids: Tensor) -> None:
        # Move each entry toward the running average of the vectors that snapped to it.
        size = self.codebook_sizes[level]
        flat, flat_ids = shrunk.reshape(-1, self.dim), ids.reshape(-1)
        counts = torch.bincount(flat_ids, minlength=size).to(flat.dtype)
        sums = torch.zeros(size, self.dim, dtype=flat.dtype, device=flat.device).index_add_(0, flat_ids, flat)
        ema_count = getattr(self, f"ema_count_{level}")
        ema_sum = getattr(self, f"ema_sum_{level}")
        ema_count.mul_(self.ema_decay).add_(counts, alpha=1 - self.ema_decay)
        ema_sum.mul_(self.ema_decay).add_(sums, alpha=1 - self.ema_decay)
        # Laplace smoothing keeps an unused entry from dividing by a count near zero.
        total = ema_count.sum()
        smoothed = (ema_count + _SMOOTHING) / (total + size * _SMOOTHING) * total
        self.codebook(level).copy_(ema_sum / smoothed[:, None])

    def _restart_dead(self, level: int, shrunk: Tensor, sq_dist: Tensor) -> None:
        ema_count = getattr(self, f"ema_count_{level}")
        even_share = ema_count.mean()
        dead = ema_count < self.dead_fraction * even_share
        n_dead = int(dead.sum())
        if n_dead == 0:
            return
        fresh = sample_weighted(shrunk.reshape(-1, self.dim), sq_dist.reshape(-1), n_dead)
        self.codebook(level)[dead] = fresh
        # Give revived entries an even share so they are not declared dead again at once.
        ema_count[dead] = even_share
        getattr(self, f"ema_sum_{level}")[dead] = fresh * even_share
