"""Region encoder: lets a token's vector depend on its region before it is quantized."""

import torch
from torch import Tensor, nn

from smolncm.tokenizer.config import TokenizerConfig


class RegionEncoder(nn.Module):
    """A small bidirectional transformer run on each region alone: (B, L, d) -> (B, L, d).

    Without it the quantizer sees the bare embedding table, so a code is a fixed function
    of the words under it. Attention never leaves a region: BLANK and MORE need a region's
    codes to stay the same whatever follows it.
    """

    def __init__(self, config: TokenizerConfig) -> None:
        super().__init__()
        self.region_size = config.region_size
        self.position = nn.Embedding(config.region_size, config.dim)
        nn.init.normal_(self.position.weight, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=config.dim,
            nhead=config.decoder_heads,
            dim_feedforward=4 * config.dim,
            # No dropout: the codes are the generator's targets and should be the same
            # function of the text in training and at evaluation.
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=config.encoder_layers, enable_nested_tensor=False)

    def forward(self, z: Tensor) -> Tensor:
        batch, length, dim = z.shape
        regions = z.reshape(batch * length // self.region_size, self.region_size, dim)
        positions = torch.arange(self.region_size, device=z.device)
        return self.blocks(regions + self.position(positions)).reshape(batch, length, dim)
