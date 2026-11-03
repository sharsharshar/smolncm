"""The autoregressive baseline: SmolLM2-135M's architecture trained on the same data as NCM."""

from smolncm.ar.model import SMOLLM2_135M, ar_config, build_ar
from smolncm.ar.sft import ARBatch, ar_sft_batch

__all__ = ["ARBatch", "SMOLLM2_135M", "ar_config", "ar_sft_batch", "build_ar"]
