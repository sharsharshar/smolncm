"""A small left-to-right decoder over the canvas (ablation; owner, 2026-11-29: "maybe try 1").

The tokenizer's own decoder writes every token at once, and the generator's fine levels pick many
positions at once: neither sees its neighbours' choices, which is where the broken phrases come
from (docs/STATUS.md, gap-diag). This decoder reads the whole canvas in one parallel pass, then
writes the tokens one at a time, each seeing the tokens before it. It trains on a frozen
tokenizer's canvases cut at a random level, so one decoder can finish a canvas from any level.
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from smolncm.generator.transformer import RMSNorm, TransformerLayer, rotary
from smolncm.tokenizer.model import NCMTokenizer


@dataclass(frozen=True)
class CausalDecoderConfig:
    vocab_size: int = 49_152
    canvas_dim: int = 384
    width: int = 384
    layers: int = 4  # left-to-right layers: the per-token cost at inference
    context_layers: int = 1  # layers that read the whole canvas, run once per answer
    heads: int = 6
    ffn_dim: int = 1024
    pad_id: int = 0
    rope_theta: float = 10_000.0
    norm_eps: float = 1e-5


class CausalDecoder(nn.Module):
    def __init__(self, config: CausalDecoderConfig) -> None:
        super().__init__()
        self.config = config
        layer = lambda: TransformerLayer(config.width, config.heads, config.heads, config.ffn_dim, config.norm_eps)  # noqa: E731
        self.canvas_in = nn.Linear(config.canvas_dim, config.width)
        self.context = nn.ModuleList(layer() for _ in range(config.context_layers))
        self.token_embedding = nn.Embedding(config.vocab_size, config.width)
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        self.start = nn.Parameter(torch.zeros(config.width))  # stands in for "the token before the first"
        self.layers = nn.ModuleList(layer() for _ in range(config.layers))
        self.norm = RMSNorm(config.width, config.norm_eps)

    def plan(self, canvas: Tensor) -> Tensor:
        """Canvas (B, L, canvas_dim) -> what each position is told about the whole plan (B, L, width)."""
        x = self.canvas_in(canvas)
        cos, sin = self._rotary(torch.arange(canvas.shape[1], device=canvas.device)[None])
        everything = torch.ones(canvas.shape[0], canvas.shape[1], canvas.shape[1], dtype=torch.bool, device=canvas.device)
        for layer in self.context:
            x, _ = layer(x, cos, sin, everything)
        return x

    def forward(self, canvas: Tensor, tokens: Tensor) -> Tensor:
        """Teacher-forced: logits (B, L, vocab) for every token given the plan and the tokens before it."""
        batch, length = tokens.shape
        before = torch.cat([self.start.expand(batch, 1, -1), self.token_embedding(tokens[:, :-1])], dim=1)
        x = self.plan(canvas) + before
        cos, sin = self._rotary(torch.arange(length, device=tokens.device)[None])
        earlier = torch.ones(length, length, dtype=torch.bool, device=tokens.device).tril()[None].expand(batch, -1, -1)
        for layer in self.layers:
            x, _ = layer(x, cos, sin, earlier)
        return self.norm(x) @ self.token_embedding.weight.T

    @torch.no_grad()
    def write(self, canvas: Tensor) -> list[int]:
        """Greedy tokens for one canvas (1, L, canvas_dim), PAD from the first PAD on. Each layer's
        keys and values are cached, so a step costs one position through the left-to-right layers."""
        length, pad = canvas.shape[1], self.config.pad_id
        plan = self.plan(canvas)
        caches: list = [None] * len(self.layers)
        before, out = self.start.view(1, 1, -1), []
        for i in range(length):
            x = plan[:, i : i + 1] + before
            cos, sin = self._rotary(torch.tensor([[i]], device=canvas.device))
            seen = torch.ones(1, 1, i + 1, dtype=torch.bool, device=canvas.device)
            for j, layer in enumerate(self.layers):
                x, (k, v) = layer(x, cos, sin, seen, past=caches[j])
                caches[j] = (k, v) if caches[j] is None else (torch.cat([caches[j][0], k], dim=2), torch.cat([caches[j][1], v], dim=2))
            token = int((self.norm(x)[0, 0] @ self.token_embedding.weight.T).argmax())
            out.append(token)
            if token == pad:
                break
            before = self.token_embedding.weight[token].view(1, 1, -1)
        return out + [pad] * (length - len(out))

    def _rotary(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        return rotary(positions, self.config.width // self.config.heads, self.config.rope_theta)


def decoder_loss(decoder: CausalDecoder, canvas: Tensor, tokens: Tensor) -> Tensor:
    logits = decoder(canvas, tokens)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), tokens.reshape(-1))


@torch.no_grad()
def random_cutoff_canvas(tokenizer: NCMTokenizer, tokens: Tensor, generator: torch.Generator | None = None,
                         lowest: int = 1, cutoff: int | None = None) -> tuple[Tensor, Tensor]:
    """The frozen tokenizer's canvas for tokens (B, L), each row keeping only its first k levels:
    k drawn evenly from lowest..all levels, or `cutoff` for every row. Returns (canvas, k per row)."""
    levels = tokenizer.config.num_levels
    encoding = tokenizer.quantizer(tokenizer.embed(tokens), update=False)
    if cutoff is None:
        cutoffs = torch.randint(lowest, levels + 1, (tokens.shape[0],), generator=generator).to(tokens.device)
    else:
        cutoffs = torch.full((tokens.shape[0],), cutoff, device=tokens.device)
    canvas = torch.zeros_like(encoding.contributions[0])
    for level, contribution in enumerate(encoding.contributions):
        canvas = canvas + (level < cutoffs)[:, None, None].to(contribution.dtype) * contribution
    return canvas, cutoffs


def save_causal_decoder(decoder: CausalDecoder, path: Path, **info) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(decoder.config), "model": decoder.state_dict(), **info}, path)


def load_causal_decoder(path: Path, device: str) -> CausalDecoder:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    decoder = CausalDecoder(CausalDecoderConfig(**checkpoint["config"])).to(device)
    decoder.load_state_dict(checkpoint["model"])
    return decoder.eval().requires_grad_(False)
