"""The NCM tokenizer: a multiscale residual VQ-VAE over fixed-size regions."""

from smolncm.tokenizer.config import TokenizerConfig
from smolncm.tokenizer.model import NCMTokenizer, TokenizerOutput
from smolncm.tokenizer.quantizer import Encoding, MultiscaleQuantizer

__all__ = [
    "Encoding",
    "MultiscaleQuantizer",
    "NCMTokenizer",
    "TokenizerConfig",
    "TokenizerOutput",
]
