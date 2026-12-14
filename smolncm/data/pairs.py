"""(prompt, canvas) pairs grouped by canvas region count.

Canvases are fixed-width per bucket; prompts vary from 0 to 1024 tokens, so they are stored
flat with offsets instead of padded. A dataset directory may hold several parts (one per
data-prep worker); they are read as one dataset.
"""

import json
import resource
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

_META = "meta.json"


@dataclass(frozen=True)
class PairBatch:
    prompt: torch.Tensor  # (B, P) padded with pad_id past prompt_len
    prompt_len: torch.Tensor  # (B,)
    canvas: torch.Tensor  # (B, regions * region_size)
    regions: int


class PairWriter:
    def __init__(self, region_size: int, max_regions: int) -> None:
        self.region_size = region_size
        self.max_regions = max_regions
        self._canvases: dict[int, list[np.ndarray]] = {}
        self._prompts: dict[int, list[np.ndarray]] = {}
        self.canvas_tokens = 0
        self.prompt_tokens = 0

    def add(self, prompt: np.ndarray, canvas: np.ndarray) -> None:
        regions, leftover = divmod(len(canvas), self.region_size)
        if leftover or not 1 <= regions <= self.max_regions:
            raise ValueError(f"canvas of length {len(canvas)} is not 1..{self.max_regions} whole regions")
        self._canvases.setdefault(regions, []).append(canvas.astype(np.uint16))
        self._prompts.setdefault(regions, []).append(np.asarray(prompt, dtype=np.uint16))
        self.canvas_tokens += len(canvas)
        self.prompt_tokens += len(prompt)

    def save(self, directory: Path, extra_meta: dict | None = None) -> dict[int, int]:
        """extra_meta is stored alongside, e.g. which documents a pretraining part used."""
        directory.mkdir(parents=True, exist_ok=True)
        rows = {}
        for regions in sorted(self._canvases):
            prompts = self._prompts[regions]
            offsets = np.concatenate([[0], np.cumsum([len(p) for p in prompts])]).astype(np.int64)
            np.save(directory / f"canvas_{regions:02d}.npy", np.stack(self._canvases[regions]))
            np.save(directory / f"prompt_{regions:02d}.npy", np.concatenate(prompts) if offsets[-1] else np.zeros(0, np.uint16))
            np.save(directory / f"offsets_{regions:02d}.npy", offsets)
            rows[regions] = len(prompts)
        meta = {"region_size": self.region_size, "max_regions": self.max_regions, "rows": rows,
                "canvas_tokens": self.canvas_tokens, "prompt_tokens": self.prompt_tokens, **(extra_meta or {})}
        (directory / _META).write_text(json.dumps(meta, indent=2))
        return rows


@dataclass(frozen=True)
class _Group:
    regions: int
    canvas: np.ndarray
    prompts: np.ndarray
    offsets: np.ndarray


def _allow_open_files() -> None:
    # Every (part, region count) keeps two memory maps open, so a full pretraining set (250
    # parts) needs ~8,000 file handles; container defaults allow 1,024 unless raised.
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft < hard:
        resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))


class PairDataset:
    def __init__(self, directory: Path) -> None:
        metas = sorted(directory.glob(f"**/{_META}"))
        if not metas:
            raise FileNotFoundError(f"no {_META} under {directory}; run scripts/prepare_generator_data.py first")
        _allow_open_files()
        self.groups: list[_Group] = []
        layouts = set()
        for meta_path in metas:
            meta, part = json.loads(meta_path.read_text()), meta_path.parent
            layouts.add((meta["region_size"], meta["max_regions"]))
            for regions in meta["rows"]:
                r = int(regions)
                self.groups.append(_Group(
                    r,
                    np.load(part / f"canvas_{r:02d}.npy", mmap_mode="r"),
                    np.load(part / f"prompt_{r:02d}.npy", mmap_mode="r"),
                    np.load(part / f"offsets_{r:02d}.npy"),
                ))
        if len(layouts) != 1:
            raise ValueError(f"parts under {directory} were prepared with different layouts: {layouts}")
        self.region_size, self.max_regions = layouts.pop()
        tokens = np.array([g.canvas.size + len(g.prompts) for g in self.groups], dtype=np.float64)
        self._share = tokens / tokens.sum()

    @property
    def canvas_tokens(self) -> int:
        return int(sum(g.canvas.size for g in self.groups))

    def sample(self, tokens_per_batch: int, pad_id: int, rng: np.random.Generator) -> PairBatch:
        """A random batch from one (part, region count) group, picked in proportion to its tokens."""
        group = self.groups[int(rng.choice(len(self.groups), p=self._share))]
        mean_prompt = len(group.prompts) / len(group.canvas)
        batch = max(1, int(tokens_per_batch // (group.canvas.shape[1] + mean_prompt)))
        # Rows are padded to the longest prompt in the batch. Sorting a uniform draw by prompt
        # length and cutting it into runs that fit the budget once padded keeps padding small;
        # picking one run uniformly gives every drawn row the same chance, so the mix of
        # prompt lengths is unchanged.
        rows = rng.integers(0, len(group.canvas), size=8 * batch)
        lengths = group.offsets[rows + 1] - group.offsets[rows]
        order = np.argsort(lengths, kind="stable")
        rows, lengths = rows[order], lengths[order]
        width, runs, start = group.canvas.shape[1], [], 0
        for end in range(1, len(rows) + 1):
            if end == len(rows) or (end + 1 - start) * (width + int(lengths[end])) > tokens_per_batch:
                runs.append((start, end))
                start = end
        start, end = runs[int(rng.integers(len(runs)))]
        return _gather(group, np.sort(rows[start:end]), pad_id)

    def sample_canvas(self, tokens_per_batch: int, pad_id: int, rng: np.random.Generator) -> PairBatch:
        """A random batch holding tokens_per_batch canvas tokens; prompts ride along uncounted.

        For tokenizer training, whose cost and step size are set by the canvas alone.
        """
        share = np.array([g.canvas.size for g in self.groups], dtype=np.float64)
        group = self.groups[int(rng.choice(len(self.groups), p=share / share.sum()))]
        batch = max(1, tokens_per_batch // group.canvas.shape[1])
        return _gather(group, np.sort(rng.integers(0, len(group.canvas), size=batch)), pad_id)

    def fixed_batches(self, tokens_per_batch: int, pad_id: int) -> list[PairBatch]:
        """The first rows of each region count (from the first part holding it), for evaluation."""
        seen, batches = set(), []
        for group in sorted(self.groups, key=lambda g: g.regions):
            if group.regions in seen:
                continue
            seen.add(group.regions)
            batch = max(1, tokens_per_batch // group.canvas.shape[1])
            batches.append(_gather(group, np.arange(min(batch, len(group.canvas))), pad_id))
        return batches


def _gather(group: _Group, rows: np.ndarray, pad_id: int) -> PairBatch:
    prompts = [group.prompts[group.offsets[r] : group.offsets[r + 1]] for r in rows]
    lengths = [len(p) for p in prompts]
    padded = np.full((len(rows), max(lengths, default=0)), pad_id, dtype=np.int64)
    for i, prompt in enumerate(prompts):
        padded[i, : len(prompt)] = prompt
    return PairBatch(
        prompt=torch.from_numpy(padded),
        prompt_len=torch.tensor(lengths, dtype=torch.long),
        canvas=torch.from_numpy(group.canvas[rows].astype(np.int64)),
        regions=group.regions,
    )
