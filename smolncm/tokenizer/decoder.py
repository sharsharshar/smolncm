"""Canvas decoder: turns the final canvas back into token predictions."""

import torch
from torch import Tensor, nn

from smolncm.tokenizer.config import TokenizerConfig


class CanvasDecoder(nn.Module):
    """A small bidirectional transformer over the whole canvas: (B, L, d) -> (B, L, vocab).

    Kept small on purpose: it should transcribe the codes, not author text. The output
    layer reuses the token embedding table unless config.tie_output is off.
    """

    def __init__(self, config: TokenizerConfig, token_embedding: nn.Embedding) -> None:
        super().__init__()
        self.position = nn.Embedding(config.max_len, config.dim)
        nn.init.normal_(self.position.weight, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=config.dim,
            nhead=config.decoder_heads,
            dim_feedforward=4 * config.dim,
            dropout=config.decoder_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=config.decoder_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(config.dim)
        if config.tie_output:
            self.token_embedding = token_embedding
        else:
            self.output = nn.Linear(config.dim, config.vocab_size, bias=False)
            nn.init.normal_(self.output.weight, std=0.02)

    def forward(self, canvas: Tensor) -> Tensor:
        positions = torch.arange(canvas.shape[1], device=canvas.device)
        hidden = self.blocks(canvas + self.position(positions))
        hidden = self.norm(hidden)
        if hasattr(self, "output"):
            return self.output(hidden)
        return hidden @ self.token_embedding.weight.T
