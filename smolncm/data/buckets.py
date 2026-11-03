"""Sequences grouped by region count, so every batch is one clean (B, L) grid."""

import json
from pathlib import Path

import numpy as np
import torch

_META = "meta.json"


class BucketWriter:
    def __init__(self, region_size: int, max_regions: int) -> None:
        self.region_size = region_size
        self.max_regions = max_regions
        self._rows: dict[int, list[np.ndarray]] = {}
        self.tokens = 0

    def add(self, sequence: np.ndarray) -> None:
        regions, leftover = divmod(len(sequence), self.region_size)
        if leftover or not 1 <= regions <= self.max_regions:
            raise ValueError(f"sequence of length {len(sequence)} is not 1..{self.max_regions} whole regions")
        self._rows.setdefault(regions, []).append(sequence)
        self.tokens += len(sequence)

    def save(self, directory: Path) -> dict[int, int]:
        """Write one regions_NN.npy per region count plus meta.json. Returns rows per bucket."""
        directory.mkdir(parents=True, exist_ok=True)
        counts = {}
        for regions, rows in sorted(self._rows.items()):
            np.save(directory / f"regions_{regions:02d}.npy", np.stack(rows))
            counts[regions] = len(rows)
        meta = {"region_size": self.region_size, "max_regions": self.max_regions, "rows": counts}
        (directory / _META).write_text(json.dumps(meta, indent=2))
        return counts


class BucketDataset:
    """Memory-mapped buckets written by BucketWriter."""

    def __init__(self, directory: Path) -> None:
        meta_path = directory / _META
        if not meta_path.exists():
            raise FileNotFoundError(f"no {_META} in {directory}; run scripts/prepare_tokenizer_data.py first")
        meta = json.loads(meta_path.read_text())
        self.region_size = meta["region_size"]
        self.max_regions = meta["max_regions"]
        self.buckets = {
            int(regions): np.load(directory / f"regions_{int(regions):02d}.npy", mmap_mode="r")
            for regions in meta["rows"]
        }
        if not self.buckets:
            raise ValueError(f"{directory} has no data")
        self._keys = sorted(self.buckets)
        tokens = np.array([self.buckets[k].size for k in self._keys], dtype=np.float64)
        self._token_share = tokens / tokens.sum()

    @property
    def tokens(self) -> int:
        return int(sum(rows.size for rows in self.buckets.values()))

    def sample(self, tokens_per_batch: int, rng: np.random.Generator) -> torch.Tensor:
        """A random batch from one bucket. Buckets are picked in proportion to their tokens,
        so every stored token is equally likely to be seen."""
        rows = self.buckets[int(rng.choice(self._keys, p=self._token_share))]
        batch = max(1, tokens_per_batch // rows.shape[1])
        # Sorted indices keep memory-mapped reads mostly sequential.
        idx = np.sort(rng.integers(0, len(rows), size=batch))
        return torch.from_numpy(rows[idx].astype(np.int64))

    def fixed_batches(self, tokens_per_batch: int) -> list[torch.Tensor]:
        """One deterministic batch per bucket (its first rows), for evaluation across all lengths."""
        batches = []
        for regions in self._keys:
            rows = self.buckets[regions]
            batch = max(1, tokens_per_batch // rows.shape[1])
            batches.append(torch.from_numpy(rows[:batch].astype(np.int64)))
        return batches

    def init_sample(self, sequences: int) -> torch.Tensor:
        """Rows from the longest bucket, for k-means initialization of the codebooks."""
        rows = self.buckets[self._keys[-1]]
        return torch.from_numpy(rows[:sequences].astype(np.int64))
