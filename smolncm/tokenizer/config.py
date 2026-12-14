"""Hyperparameters for the NCM tokenizer. Every default is a decision in DESIGN.md."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TokenizerConfig:
    """Tokenizer settings.

    Lengths are in text tokens. An input of n regions has n * region_size positions.
    schedule[k] is how many positions each region gets at level k + 1, so a level-(k + 1)
    code covers region_size // schedule[k] tokens.
    """

    vocab_size: int = 49_152  # cosmo2-tokenizer, shared with the SmolLM2 baseline
    pad_id: int = 0  # cosmo2's end-of-text token; fills the tail of the last region
    dim: int = 384
    region_size: int = 32
    max_regions: int = 16  # 512 tokens covers ~98% of smol-smoltalk first answers
    schedule: tuple[int, ...] = (1, 2, 8, 32)
    codebook_sizes: tuple[int, ...] = (4096, 4096, 4096, 4096)
    decoder_layers: int = 1
    decoder_heads: int = 6
    decoder_dropout: float = 0.1
    nested_dropout_p: float = 0.5  # share of examples graded at a random earlier cutoff
    commitment_beta: float = 0.25
    ema_decay: float = 0.99
    dead_fraction: float = 0.01  # dead = running usage below this share of an even split
    restart_every: int = 100  # training steps between dead-entry checks
    # Fixes from comparing against the NCM authors' tokenizer. Off by default so checkpoints
    # trained before them still load. prequant_norm: normalize each position's vector before
    # quantizing, so its scale cannot drift away from the codebooks. tie_output: score words
    # with the input embedding table; tying rewards growing those vectors, which is the
    # drift. level_filter: a learned 3-wide filter inside each region after each level's
    # expand, so a level can add shapes rather than flat blocks.
    prequant_norm: bool = False
    tie_output: bool = True
    level_filter: bool = False
    # Shrink by area averaging and expand by linear interpolation, both inside each region,
    # instead of average and copy. Schedule entries then need not divide region_size, so
    # resolution can grow in small steps (8 -> 12 -> 16) rather than doubling.
    interpolate: bool = False
    # Transformer layers run inside each region before quantizing. 0 quantizes the bare
    # token embeddings, which is what every checkpoint before 2026-12-14 does.
    encoder_layers: int = 0

    def __post_init__(self) -> None:
        _validate(self)

    @property
    def num_levels(self) -> int:
        return len(self.schedule)

    @property
    def max_len(self) -> int:
        return self.region_size * self.max_regions

    @property
    def group_sizes(self) -> tuple[int, ...]:
        """Tokens covered by one position at each level."""
        return tuple(self.region_size // positions for positions in self.schedule)


def _validate(config: TokenizerConfig) -> None:
    schedule = config.schedule
    if not schedule:
        raise ValueError("schedule must have at least one level")
    # Equal neighbours are allowed: a repeated level is another residual pass at the same
    # resolution, which adds codes per token without a finer grid.
    if any(b < a for a, b in zip(schedule, schedule[1:])):
        raise ValueError(f"schedule must never decrease, got {schedule}")
    if schedule[-1] != config.region_size:
        raise ValueError(
            f"the last level must have one position per token: schedule[-1]={schedule[-1]}, "
            f"region_size={config.region_size}"
        )
    if not config.interpolate and any(config.region_size % positions for positions in schedule):
        raise ValueError(f"every schedule entry must divide region_size={config.region_size}, got {schedule}; "
                         "only an interpolating tokenizer can use other entries")
    if len(config.codebook_sizes) != len(schedule):
        raise ValueError(
            f"need one codebook size per level: {len(config.codebook_sizes)} sizes for {len(schedule)} levels"
        )
    if any(size < 1 for size in config.codebook_sizes):
        raise ValueError(f"codebook sizes must be positive, got {config.codebook_sizes}")
    if not 0 <= config.pad_id < config.vocab_size:
        raise ValueError(f"pad_id={config.pad_id} is outside the vocabulary of {config.vocab_size}")
    if config.dim % config.decoder_heads:
        raise ValueError(f"dim={config.dim} must be divisible by decoder_heads={config.decoder_heads}")
    if not 0.0 <= config.nested_dropout_p <= 1.0:
        raise ValueError(f"nested_dropout_p must be in [0, 1], got {config.nested_dropout_p}")
    if not 0.0 < config.ema_decay < 1.0:
        raise ValueError(f"ema_decay must be in (0, 1), got {config.ema_decay}")
    if config.encoder_layers < 0:
        raise ValueError(f"encoder_layers must not be negative, got {config.encoder_layers}")
    if config.max_regions < 1 or config.restart_every < 1:
        raise ValueError("max_regions and restart_every must be at least 1")
