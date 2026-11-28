"""The end detector (owner, 2026-11-28): a small head that reads the finished canvas and picks the
region the answer ends in; later regions are cut.

Level 1 decides which regions to blank before any content exists, and training mixes did not
teach it where answers end (`gen-mix`, `gen-mix-l0`). This head looks afterwards instead: it
reads the generator's last pass (hidden states averaged per region) and is trained on the
model's own generated answers, so it sees extra regions filled with text, as at inference, not
the padding a teacher-forced canvas would show. It only cuts; it never adds regions.
"""

from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class EndDetector(nn.Module):
    def __init__(self, dim: int, hidden: int = 256, max_regions: int = 16) -> None:
        super().__init__()
        self.dim, self.hidden, self.max_regions = dim, hidden, max_regions
        self.inner = nn.Linear(dim, hidden)
        self.out = nn.Linear(hidden, 1)
        # Where answers end also depends on how far in a region sits, whatever it holds.
        self.region_bias = nn.Parameter(torch.zeros(max_regions))

    def scores(self, features: Tensor) -> Tensor:
        """features (B, R, dim) -> (B, R): a higher score means the answer more likely ends there."""
        regions = features.shape[1]
        return self.out(F.gelu(self.inner(features.float()))).squeeze(-1) + self.region_bias[:regions]

    @torch.no_grad()
    def pick(self, features: Tensor) -> int:
        """features (R, dim) for one answer -> index of the region it ends in."""
        return int(self.scores(features[None])[0].argmax())


def region_means(hidden: Tensor, per_region: int) -> Tensor:
    """(n, dim) hidden states of one answer's positions -> (n / per_region, dim)."""
    return hidden.float().reshape(-1, per_region, hidden.shape[-1]).mean(dim=1)


def _batch(features: Sequence[Tensor], targets: Sequence[int], device) -> tuple[Tensor, Tensor, Tensor]:
    width = max(f.shape[0] for f in features)
    x = torch.zeros(len(features), width, features[0].shape[1], device=device)
    mask = torch.zeros(len(features), width, dtype=torch.bool, device=device)
    for i, f in enumerate(features):
        x[i, : f.shape[0]] = f.to(device).float()
        mask[i, : f.shape[0]] = True
    return x, mask, torch.tensor(list(targets), device=device)


def end_loss(detector: EndDetector, x: Tensor, mask: Tensor, target: Tensor) -> Tensor:
    """Cross-entropy over each answer's own regions; regions it does not have are excluded."""
    return F.cross_entropy(detector.scores(x).masked_fill(~mask, float("-inf")), target)


def train_end_detector(features: Sequence[Tensor], targets: Sequence[int], dim: int, steps: int = 2000,
                       lr: float = 1e-3, batch: int = 256, weight_decay: float = 0.01, seed: int = 0,
                       device: str = "cpu", max_regions: int = 16) -> EndDetector:
    """features[i] (R_i, dim); targets[i] in [0, R_i): the region answer i should end in."""
    torch.manual_seed(seed)
    detector = EndDetector(dim, max_regions=max_regions).to(device)
    optimizer = torch.optim.AdamW(detector.parameters(), lr=lr, weight_decay=weight_decay)
    order = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        picks = torch.randint(len(features), (min(batch, len(features)),), generator=order).tolist()
        x, mask, target = _batch([features[i] for i in picks], [targets[i] for i in picks], device)
        loss = end_loss(detector, x, mask, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return detector.eval()


@torch.no_grad()
def end_accuracy(detector: EndDetector, features: Sequence[Tensor], targets: Sequence[int]) -> float:
    return sum(detector.pick(f) == t for f, t in zip(features, targets)) / len(targets)


def save_end_detector(detector: EndDetector, path: Path, **info) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": detector.state_dict(), "dim": detector.dim, "hidden": detector.hidden,
                "max_regions": detector.max_regions, "info": info}, path)


def load_end_detector(path: Path, device: str) -> EndDetector:
    saved = torch.load(path, map_location=device, weights_only=False)
    detector = EndDetector(saved["dim"], saved["hidden"], saved["max_regions"])
    detector.load_state_dict(saved["state"])
    return detector.to(device).eval()
