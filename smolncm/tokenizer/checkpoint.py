"""Loading a trained tokenizer, frozen, for generator training and inference."""

from pathlib import Path

import torch

from smolncm.tokenizer.config import TokenizerConfig
from smolncm.tokenizer.model import NCMTokenizer


def load_tokenizer(path: Path, device: str) -> NCMTokenizer:
    if not path.exists():
        raise FileNotFoundError(f"no tokenizer checkpoint at {path}; train one with scripts/train_tokenizer.py")
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = TokenizerConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in checkpoint["config"].items()})
    tokenizer = NCMTokenizer(config).to(device)
    tokenizer.load_state_dict(checkpoint["model"])
    tokenizer.eval().requires_grad_(False)
    return tokenizer
