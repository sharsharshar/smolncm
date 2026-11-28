"""The NCM generator: reads the question and the canvas so far, predicts each level's codes."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from smolncm.generator.config import GeneratorConfig
from smolncm.generator.layout import Layout, build_layout, to_block_mask
from smolncm.generator.transformer import RMSNorm, TransformerLayer, rotary

QUESTION_STICKER, LEVEL0_STICKER = 0, 1
ATTENTION_BACKENDS = ("sdpa", "flex")


@dataclass(frozen=True)
class LevelBlock:
    level: int  # 0-based: 0 is level 1
    canvas: Tensor  # (B, n, canvas_dim): the canvas so far, shrunk to this level's positions
    valid: Tensor  # (B, n) bool: positions that exist (not trimmed, not padding)
    # Second pass of a two-step level: (n,) bool, True where the code is already chosen and sits
    # on the canvas. None for an ordinary pass.
    chosen: Tensor | None = None


@dataclass(frozen=True)
class GeneratorOutput:
    level0_logits: Tensor | None  # (B, max_regions): class r means r + 1 regions
    level_logits: tuple[Tensor, ...]  # one (B, n, options) per block, in the order given
    hidden: tuple[Tensor, ...] = ()  # one (B, n, dim) per block: the normed states the heads read


@dataclass(frozen=True)
class PromptCache:
    """The question's keys and values at every layer. The question only ever attends to
    itself, so they are the same at every level and can be computed once per answer."""

    prompt_len: Tensor  # (B,) including the start token
    width: int
    keys: tuple[Tensor, ...]
    values: tuple[Tensor, ...]


class NCMGenerator(nn.Module):
    def __init__(self, config: GeneratorConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.dim)
        self.canvas_projection = nn.Linear(config.canvas_dim, config.dim)
        # Learned "stickers": 0 = question, 1 = level 0, 2 + k = level k + 1. Level 0 has no
        # input of its own, so its sticker is the whole input at that position.
        self.stickers = nn.Embedding(config.num_levels + 2, config.dim)
        self.region_stickers = nn.Embedding(config.max_regions, config.dim) if config.region_sticker else None
        # One row per (level, slot): level k's slots start at the sum of the earlier levels' sizes.
        self.slot_stickers = nn.Embedding(sum(config.schedule), config.dim) if config.slot_sticker else None
        # Second pass of a two-step level: 0 = still to choose, 1 = already chosen.
        self.step_stickers = nn.Embedding(2, config.dim) if config.two_step else None
        self.layers = nn.ModuleList(
            TransformerLayer(config.dim, config.heads, config.kv_heads, config.ffn_dim, config.norm_eps)
            for _ in range(config.layers)
        )
        self.norm = RMSNorm(config.dim, config.norm_eps)
        self.level0_head = nn.Linear(config.dim, config.max_regions, bias=False)
        self.level_heads = nn.ModuleList(
            nn.Linear(config.dim, size + (2 if level == 0 else 0), bias=False)
            for level, size in enumerate(config.codebook_sizes)
        )
        self.apply(self._init)

    def forward(
        self,
        prompt: Tensor | None,
        prompt_len: Tensor | None,
        blocks: Sequence[LevelBlock],
        with_level0: bool,
        cache: PromptCache | None = None,
        attention: str = "sdpa",
    ) -> GeneratorOutput:
        """prompt (B, P) token IDs padded past prompt_len (B,). Training passes every level's
        block at once; inference passes one block per call, reusing `cache` for the question.
        attention="flex" uses FlexAttention (training on GPU); the cached path is always sdpa."""
        if attention not in ATTENTION_BACKENDS:
            raise ValueError(f"attention must be one of {ATTENTION_BACKENDS}, got {attention!r}")
        if cache is not None:
            return self._forward_cached(cache, blocks, with_level0)
        prompt, prompt_len = self._with_start(prompt, prompt_len)
        pieces = [self._question(prompt), *self._answer_inputs(blocks, with_level0, prompt.shape[0])]
        layout = build_layout(prompt_len, prompt.shape[1], with_level0, self._specs(blocks), dense_mask=attention == "sdpa")
        mask = to_block_mask(layout) if attention == "flex" else layout.mask
        x = torch.cat(pieces, dim=1)
        cos, sin = rotary(layout.positions, self.config.dim // self.config.heads, self.config.rope_theta)
        for layer in self.layers:
            x, _ = layer(x, cos, sin, mask)
        return self._heads(x, layout, blocks, with_level0, offset=0)

    def encode_prompt(self, prompt: Tensor, prompt_len: Tensor) -> PromptCache:
        prompt, prompt_len = self._with_start(prompt, prompt_len)
        layout = build_layout(prompt_len, prompt.shape[1], False, [])
        cos, sin = rotary(layout.positions, self.config.dim // self.config.heads, self.config.rope_theta)
        x, keys, values = self._question(prompt), [], []
        for layer in self.layers:
            x, (k, v) = layer(x, cos, sin, layout.mask)
            keys.append(k)
            values.append(v)
        return PromptCache(prompt_len, prompt.shape[1], tuple(keys), tuple(values))

    def _forward_cached(self, cache: PromptCache, blocks: Sequence[LevelBlock], with_level0: bool) -> GeneratorOutput:
        batch = cache.prompt_len.shape[0]
        layout = build_layout(cache.prompt_len, cache.width, with_level0, self._specs(blocks))
        # Only the new positions are computed; they attend to the cached question plus themselves.
        new = slice(cache.width, None)
        cos, sin = rotary(layout.positions[:, new], self.config.dim // self.config.heads, self.config.rope_theta)
        x = torch.cat(self._answer_inputs(blocks, with_level0, batch), dim=1)
        for layer, k, v in zip(self.layers, cache.keys, cache.values):
            x, _ = layer(x, cos, sin, layout.mask[:, new], past=(k, v))
        return self._heads(x, layout, blocks, with_level0, offset=cache.width)

    def _with_start(self, prompt: Tensor, prompt_len: Tensor) -> tuple[Tensor, Tensor]:
        # Without anything to attend to, level 1's positions all start identical (empty canvas)
        # and rotary positions can't separate them: they change attention weights, not values.
        start = torch.full((prompt.shape[0], 1), self.config.start_id, dtype=prompt.dtype, device=prompt.device)
        return torch.cat([start, prompt], dim=1), prompt_len + 1

    def _question(self, prompt: Tensor) -> Tensor:
        return self.token_embedding(prompt) + self.stickers.weight[QUESTION_STICKER]

    def _answer_inputs(self, blocks: Sequence[LevelBlock], with_level0: bool, batch: int) -> list[Tensor]:
        pieces = [self.stickers.weight[LEVEL0_STICKER].expand(batch, 1, -1)] if with_level0 else []
        for block in blocks:
            piece = self.canvas_projection(block.canvas) + self.stickers.weight[2 + block.level]
            if self.region_stickers is not None:
                per_region = self.config.schedule[block.level]
                region = torch.arange(block.canvas.shape[1], device=piece.device) // per_region
                piece = piece + self.region_stickers(region.clamp(max=self.config.max_regions - 1))
            if self.slot_stickers is not None:
                per_region = self.config.schedule[block.level]
                slot = torch.arange(block.canvas.shape[1], device=piece.device) % per_region
                piece = piece + self.slot_stickers(slot + sum(self.config.schedule[: block.level]))
            if block.chosen is not None:
                piece = piece + self.step_stickers(block.chosen.to(piece.device).long())
            pieces.append(piece)
        return pieces

    def _specs(self, blocks: Sequence[LevelBlock]) -> list[tuple[float, Tensor]]:
        # A float: with an interpolating tokenizer a position can cover 32 / 12 tokens.
        return [(self.config.region_size / self.config.schedule[b.level], b.valid) for b in blocks]

    def _heads(self, x: Tensor, layout: Layout, blocks, with_level0: bool, offset: int) -> GeneratorOutput:
        x = self.norm(x)
        level0 = self.level0_head(x[:, layout.level0.start - offset]) if with_level0 else None
        hidden = tuple(x[:, s.start - offset : s.stop - offset] for s in layout.blocks)
        logits = tuple(self.level_heads[b.level](h) for b, h in zip(blocks, hidden))
        return GeneratorOutput(level0_logits=level0, level_logits=logits, hidden=hidden)

    def _init(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=self.config.init_std)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)
