"""Data-parallel training across the GPUs of one node (launched with torchrun).

Single-process runs (no torchrun) take the same code path with world size 1.
"""

import os
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist

STOP_FILE = "STOP"  # touch <out_dir>/STOP to make a run checkpoint, evaluate and exit cleanly


@dataclass(frozen=True)
class Run:
    rank: int = 0
    world: int = 1
    local_rank: int = 0

    @property
    def main(self) -> bool:
        return self.rank == 0


def init_distributed(device: str) -> tuple[Run, str]:
    """Join the torchrun group if there is one. Returns the run and this rank's device."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world == 1:
        return Run(), device
    local = int(os.environ["LOCAL_RANK"])
    if device.startswith("cuda"):
        torch.cuda.set_device(local)
        device = f"cuda:{local}"
    dist.init_process_group("nccl" if device.startswith("cuda") else "gloo")
    return Run(rank=dist.get_rank(), world=world, local_rank=local), device


def shutdown(run: Run) -> None:
    if run.world > 1:
        dist.destroy_process_group()


def barrier(run: Run) -> None:
    if run.world > 1:
        dist.barrier()


def seed_step(seed: int, run: Run, step: int):
    """Fresh random state derived from (seed, rank, step).

    Every step's data and corruption depend only on these three numbers, so a run resumed
    from step N continues exactly as the uninterrupted run would have."""
    import numpy as np

    torch.manual_seed((seed * 1_000_003 + run.rank * 10_007 + step) % (2**63))
    return np.random.default_rng([seed, run.rank, step])


def should_stop(deadline: float | None, out_dir: Path, run: Run, device: str) -> bool:
    """True on every rank once the deadline passes or a STOP file appears (rank 0 decides)."""
    local = (deadline is not None and time.time() >= deadline) or (out_dir / STOP_FILE).exists()
    if run.world == 1:
        return local
    flag = torch.tensor([int(local) if run.main else 0], device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item())
