"""The NCM tokenizer: embedding, multiscale quantizer and canvas decoder."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from smolncm.tokenizer.config import TokenizerConfig
from smolncm.tokenizer.decoder import CanvasDecoder
from smolncm.tokenizer.encoder import RegionEncoder
from smolncm.tokenizer.quantizer import Encoding, MultiscaleQuantizer


@dataclass(frozen=True)
class TokenizerOutput:
    loss: Tensor
    reconstruction_loss: Tensor
    commitment_loss: Tensor
    logits: Tensor  # (B, L, vocab)
    ids: tuple[Tensor, ...]  # code IDs per level, (B, n_k)
    cutoffs: Tensor  # (B,) number of levels the decoder saw for each example
    z: Tensor  # (B, L, d) what the quantizer saw, with gradients; the rate term reads it
    encoding: Encoding


class NCMTokenizer(nn.Module):
    def __init__(self, config: TokenizerConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.dim)
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.encoder = RegionEncoder(config) if config.encoder_layers else None
        self.quantizer = MultiscaleQuantizer(
            dim=config.dim,
            group_sizes=config.group_sizes,
            codebook_sizes=config.codebook_sizes,
            ema_decay=config.ema_decay,
            dead_fraction=config.dead_fraction,
            restart_every=config.restart_every,
            region_size=config.region_size,
            level_filter=config.level_filter,
            schedule=config.schedule if config.interpolate else None,
        )
        # No learnable scale on purpose: distances to codebook entries are not scale-invariant.
        self.prequant = nn.LayerNorm(config.dim, elementwise_affine=False) if config.prequant_norm else None
        self.decoder = CanvasDecoder(config, self.embedding)

    def embed(self, tokens: Tensor) -> Tensor:
        """Token IDs (B, L) -> the vectors the quantizer sees (B, L, d)."""
        z = self.embedding(tokens)
        if self.encoder is not None:
            z = self.encoder(z)
        return z if self.prequant is None else self.prequant(z)

    def forward(self, tokens: Tensor, cutoff: int | None = None) -> TokenizerOutput:
        """Encode tokens (B, L), decode from the first `cutoff` levels, and score.

        In training mode the cutoff is sampled per example (nested dropout) unless given.
        In eval mode it defaults to all levels. Training mode also updates the codebooks.
        """
        self._check_tokens(tokens)
        z = self.embed(tokens)
        encoding = self.quantizer(z, update=self.training)
        cutoffs = self._cutoffs(tokens.shape[0], cutoff, tokens.device)
        keep = (torch.arange(self.config.num_levels, device=tokens.device) < cutoffs[:, None]).to(z.dtype)
        canvas = torch.zeros_like(z)
        for level, contribution in enumerate(encoding.contributions):
            canvas = canvas + keep[:, level, None, None] * contribution
        # Straight-through: the decoder reads the quantized canvas, but gradients flow
        # back into the embeddings as if it had read them directly.
        logits = self.decoder(z + (canvas - z).detach())
        reconstruction = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tokens.reshape(-1))
        commitment = F.mse_loss(z, canvas)
        loss = reconstruction + self.config.commitment_beta * commitment
        if self.quantizer.filters is not None:
            # The filters learn only from pulling each cumulative canvas toward z, as in the
            # authors' code; the decoder's straight-through gradient never reaches them.
            running, fit = torch.zeros_like(z), 0.0
            for level, part in enumerate(encoding.raw):
                running = running + self.quantizer.filters[level](part)
                fit = fit + F.mse_loss(running, z.detach())
            loss = loss + fit / len(encoding.raw)
        return TokenizerOutput(
            loss=loss,
            reconstruction_loss=reconstruction,
            commitment_loss=commitment,
            logits=logits,
            ids=encoding.ids,
            cutoffs=cutoffs,
            z=z,
            encoding=encoding,
        )

    @torch.no_grad()
    def encode(self, tokens: Tensor) -> tuple[Tensor, ...]:
        """Token IDs (B, L) -> code IDs per level, each (B, n_k). Never updates codebooks."""
        self._check_tokens(tokens)
        return self.quantizer(self.embed(tokens), update=False).ids

    @torch.no_grad()
    def decode(self, ids: Sequence[Tensor]) -> Tensor:
        """Code IDs for the first 1..K levels -> token logits (B, L, vocab)."""
        return self.decoder(self.quantizer.canvas_from_ids(ids))

    @torch.no_grad()
    def init_codebooks(self, tokens: Tensor, iters: int = 10) -> None:
        """k-means initialize the codebooks from a sample of token IDs (B, L)."""
        self._check_tokens(tokens)
        self.quantizer.init_from_data(self.embed(tokens), iters)

    def _cutoffs(self, batch: int, cutoff: int | None, device: torch.device) -> Tensor:
        levels = self.config.num_levels
        if cutoff is not None:
            if not 1 <= cutoff <= levels:
                raise ValueError(f"cutoff must be between 1 and {levels}, got {cutoff}")
            return torch.full((batch,), cutoff, device=device)
        full = torch.full((batch,), levels, device=device)
        if not self.training or levels == 1:
            return full
        truncate = torch.rand(batch, device=device) < self.config.nested_dropout_p
        earlier = torch.randint(1, levels, (batch,), device=device)
        return torch.where(truncate, earlier, full)

    def _check_tokens(self, tokens: Tensor) -> None:
        if tokens.dim() != 2 or tokens.dtype != torch.long:
            raise ValueError(f"tokens must be a 2-D long tensor (B, L), got {tuple(tokens.shape)} {tokens.dtype}")
        length = tokens.shape[1]
        if length == 0 or length % self.config.region_size or length > self.config.max_len:
            raise ValueError(
                f"length {length} must be a positive multiple of {self.config.region_size} "
                f"and at most {self.config.max_len}"
            )
        if int(tokens.min()) < 0 or int(tokens.max()) >= self.config.vocab_size:
            raise ValueError(f"token IDs must be in [0, {self.config.vocab_size})")
