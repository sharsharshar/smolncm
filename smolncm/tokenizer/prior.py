"""A small prior over the tokenizer's codes, and the rate term it gives the encoder.

The prior predicts level k's codes from the text before the answer and the levels below k,
which is what the generator pays for. Trained on the hard codes it is a running reading of
how predictable the codes are. With a rate weight, the encoder is also pushed toward codes
the prior finds likely.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from smolncm.tokenizer.config import TokenizerConfig
from smolncm.tokenizer.model import NCMTokenizer, TokenizerOutput
from smolncm.tokenizer.quantizer import Encoding, MultiscaleQuantizer


@dataclass(frozen=True)
class PriorConfig:
    prefix_dim: int = 576  # SmolLM2-135M's token embedding width
    dim: int = 384
    prefix_layers: int = 2
    trunk_layers: int = 2
    heads: int = 6
    max_prefix: int = 256  # the last tokens of the prompt; the median prompt is about 60
    # The trunk runs once per level, so it reads only the causal encoder's last `memory`
    # states rather than every prompt token. With short answers a batch holds many rows, and
    # carrying 256 prompt states per row per level would cost several times the tokenizer.
    memory: int = 32
    # The soft assignment's temperature is steered, per level, until this share of its mass
    # sits on the hard code: sharp enough that the soft rate tracks the discrete codes, soft
    # enough that a neighbouring code can pull.
    target_mass: float = 0.5
    temperature_step: float = 0.02


def _blocks(dim: int, heads: int, layers: int) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=4 * dim, dropout=0.0,
                                       activation="gelu", batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)


class CodePrior(nn.Module):
    def __init__(self, tokenizer_config: TokenizerConfig, config: PriorConfig, prefix_embedding: Tensor) -> None:
        super().__init__()
        self.config = config
        levels = tokenizer_config.num_levels
        # Frozen and not saved with the prior: it is another model's table, loaded again at start.
        self.register_buffer("prefix_embedding", prefix_embedding.float(), persistent=False)
        self.prefix_in = nn.Linear(config.prefix_dim, config.dim)
        self.prefix_position = nn.Embedding(config.max_prefix, config.dim)
        self.prefix_blocks = _blocks(config.dim, config.heads, config.prefix_layers)
        self.canvas_in = nn.Linear(tokenizer_config.dim, config.dim)
        self.position = nn.Embedding(tokenizer_config.max_len, config.dim)
        self.level = nn.Embedding(levels, config.dim)
        self.trunk = _blocks(config.dim, config.heads, config.trunk_layers)
        self.norm = nn.LayerNorm(config.dim)
        self.heads = nn.ModuleList(nn.Linear(config.dim, size) for size in tokenizer_config.codebook_sizes)
        self.register_buffer("log_temperature", torch.zeros(levels))

    @property
    def temperature(self) -> Tensor:
        return self.log_temperature.exp()

    def prefix_states(self, prompt: Tensor, prompt_len: Tensor) -> tuple[Tensor, Tensor]:
        """The causal encoder's states at the last `memory` prompt tokens: (B, M, dim), and which are real (B, M).

        The encoder itself reads the last max_prefix tokens.
        """
        keep = min(prompt.shape[1], self.config.max_prefix)
        if keep == 0:
            # A batch of empty prompts: nothing to hand the trunk.
            return (prompt.new_zeros((prompt.shape[0], 0, self.config.dim), dtype=torch.float),
                    prompt.new_zeros((prompt.shape[0], 0), dtype=torch.bool))
        steps = torch.arange(keep, device=prompt.device)
        kept = prompt_len.clamp(max=keep)[:, None]
        index = (prompt_len[:, None] - kept) + steps
        # Right-aligned positions: the token just before the answer always gets the last slot.
        slot = (steps + keep - kept).clamp(max=keep - 1)
        x = self.prefix_in(self.prefix_embedding[prompt.gather(1, index.clamp(max=prompt.shape[1] - 1))])
        # Prompts are padded on the right, so a causal mask already keeps real tokens from
        # seeing padding; a padding mask here would leave an empty prompt nothing to attend to.
        causal = torch.triu(torch.ones(keep, keep, dtype=torch.bool, device=prompt.device), diagonal=1)
        states = self.prefix_blocks(x + self.prefix_position(slot), mask=causal)
        last = kept - min(keep, self.config.memory) + torch.arange(min(keep, self.config.memory), device=prompt.device)
        picked = states.gather(1, last.clamp(min=0)[..., None].expand(-1, -1, states.shape[-1]))
        return picked, last >= 0

    def forward(self, prompt: Tensor, prompt_len: Tensor, contributions: Sequence[Tensor],
                quantizer: MultiscaleQuantizer) -> list[Tensor]:
        """Scores for every level's codes, (B, n_k, K_k) each, from the prompt and the levels below."""
        levels, (batch, length, _) = len(contributions), contributions[0].shape
        below, running = [], torch.zeros_like(contributions[0])
        for part in contributions:
            below.append(running)
            running = running + part.detach()
        canvas = self.canvas_in(torch.stack(below).to(self.canvas_in.weight.dtype))  # (K, B, L, dim)
        canvas = canvas + self.position(torch.arange(length, device=canvas.device)) + self.level.weight[:, None, None]
        prefix, valid = self.prefix_states(prompt, prompt_len)
        width = prefix.shape[1]
        # Every level is its own row of one batch: the same trunk, a different canvas underneath.
        sequence = torch.cat([prefix.expand(levels, -1, -1, -1).to(canvas.dtype), canvas], dim=2)
        padding = torch.cat([~valid, valid.new_zeros((batch, length))], dim=1).repeat(levels, 1)
        hidden = self.trunk(sequence.flatten(0, 1), src_key_padding_mask=padding)[:, width:]
        hidden = self.norm(hidden).reshape(levels, batch, length, -1)
        return [self.heads[level](quantizer.down(level, hidden[level].float())) for level in range(levels)]

    @torch.no_grad()
    def steer_temperature(self, hard_mass: Tensor) -> None:
        step = self.config.temperature_step
        # Too little mass on the hard code means the assignment is too soft: cool it.
        self.log_temperature += torch.where(hard_mass < self.config.target_mass, -step, step)


def soft_logits(quantizer: MultiscaleQuantizer, z: Tensor, encoding: Encoding, temperature: Tensor) -> list[Tensor]:
    """Per level, minus the squared distance from the residual to every code, over the temperature.

    The residual at level k is z minus the hard canvas of the levels below, so the argmax is
    the code the quantizer picked, and gradients reach z only through this level's own choice.
    """
    with torch.autocast(device_type=z.device.type, enabled=False):
        z, canvas, out = z.float(), 0.0, []
        for level, contribution in enumerate(encoding.contributions):
            shrunk, book = quantizer.down(level, z - canvas), quantizer.codebook(level)
            squared = shrunk.pow(2).sum(dim=-1, keepdim=True) - 2 * shrunk @ book.T + book.pow(2).sum(dim=1)
            out.append(-squared / temperature[level])
            canvas = canvas + contribution.detach().float()
    return out


@dataclass(frozen=True)
class RateTerms:
    prior_loss: Tensor  # trains the prior: cross-entropy on the hard codes, nats per text token
    rate: Tensor  # trains the encoder: soft assignment against the prior held fixed, nats per text token
    hard_nats: Tensor  # (levels,) prior_loss split by level, detached
    hard_mass: Tensor  # (levels,) mean soft-assignment mass on the hard code
    tokens: int  # real text tokens these were measured on


def rate_terms(tokenizer: NCMTokenizer, prior: CodePrior, out: TokenizerOutput, tokens: Tensor, prompt: Tensor,
               prompt_len: Tensor, with_grad: bool, rows: Tensor | None = None) -> RateTerms:
    """The prior's loss and the encoder's rate term on `rows` of a batch the tokenizer just encoded."""
    if rows is None:
        rows = torch.arange(tokens.shape[0], device=tokens.device)
    encoding = Encoding(ids=tuple(ids[rows] for ids in out.encoding.ids),
                        contributions=tuple(c[rows].detach() for c in out.encoding.contributions),
                        raw=())
    real = int((tokens[rows] != tokenizer.config.pad_id).sum().clamp(min=1))
    scores = prior(prompt[rows], prompt_len[rows], encoding.contributions, tokenizer.quantizer)
    log_q = [F.log_softmax(s.float(), dim=-1) for s in scores]
    hard = torch.stack([F.nll_loss(lq.flatten(0, 1), ids.flatten(), reduction="sum")
                        for lq, ids in zip(log_q, encoding.ids)]) / real
    with torch.set_grad_enabled(with_grad):
        soft = soft_logits(tokenizer.quantizer, out.z[rows] if with_grad else out.z[rows].detach(), encoding,
                           prior.temperature)
        p = [F.softmax(s, dim=-1) for s in soft]
        rate = sum(-(pk * lq.detach()).sum() for pk, lq in zip(p, log_q)) / real
    hard_mass = torch.stack([pk.detach().gather(-1, ids[..., None]).mean() for pk, ids in zip(p, encoding.ids)])
    if prior.training:
        prior.steer_temperature(hard_mass)
    return RateTerms(prior_loss=hard.sum(), rate=rate, hard_nats=hard.detach(), hard_mass=hard_mass, tokens=real)
