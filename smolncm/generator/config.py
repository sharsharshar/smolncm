"""Hyperparameters for the NCM generator. Every default is a decision in DESIGN.md."""

from dataclasses import dataclass, replace

from smolncm.tokenizer.config import TokenizerConfig


@dataclass(frozen=True)
class GeneratorConfig:
    # Transformer body: SmolLM2-135M's shape, so the AR comparison differs only in method.
    vocab_size: int = 49_152
    dim: int = 576
    layers: int = 30
    heads: int = 9
    kv_heads: int = 3
    ffn_dim: int = 1536
    rope_theta: float = 10_000.0
    norm_eps: float = 1e-5
    init_std: float = 0.02
    # Canvas layout, copied from the tokenizer it was trained against.
    canvas_dim: int = 384
    region_size: int = 32
    max_regions: int = 16
    schedule: tuple[int, ...] = (1, 2, 8, 32)
    codebook_sizes: tuple[int, ...] = (4096, 4096, 4096, 4096)
    pad_id: int = 0
    interpolate: bool = False  # the tokenizer's; schedule entries then need not divide region_size
    # Every question starts with this token, so even an empty prompt gives level 1 something
    # at a fixed spot to measure distance from. SmolLM2 uses end-of-text (id 0) as its start
    # token too; it never gets confused with padding, which is hidden by prompt_len.
    start_id: int = 0
    # Share of each level's codes swapped for random ones on the input canvas (levels 1..K-1).
    corruption: tuple[float, ...] = (0.65, 0.5, 0.35)
    # Ablation (outside review, 2026-11-30; the reference configs record code corruption as a
    # uniform random rate with the first level skipped): each example draws one rate from 0 to 1
    # for all its levels instead of the fixed per-level rates, and level 1's codes stay true.
    corruption_random: bool = False
    # "level": every level counts equally in the loss (default); "code": every code does.
    loss_weighting: str = "level"
    # Placement-tolerant word loss (owner, 2026-12-11; smolncm/generator/word_loss.py): at these
    # 0-based levels the canvas the level would leave is decoded to words and scored against the
    # answer with each word allowed up to word_loss_band slots off, in order. Each such level's
    # word loss counts word_loss_weight of a level and its code loss word_loss_code_weight;
    # word_loss_skip is the cost of a slot or an answer word left unmatched. Empty: off.
    word_loss_levels: tuple[int, ...] = ()
    word_loss_weight: float = 1.0
    word_loss_code_weight: float = 1.0
    word_loss_band: int = 2
    word_loss_skip: float = 3.0
    # Ablation (fix B): also add a learned "which region" vector to every canvas position.
    region_sticker: bool = False
    # Ablation: add a learned "which slot inside its region" vector to every canvas position, one
    # per slot per level. Copy-expansion gives every position under one parent code the same
    # input, and rotary positions alone separate them only weakly.
    slot_sticker: bool = False
    # Ablation: when the input canvas was corrupted, grade each later level on the code that best
    # repairs that canvas (the tokenizer's own rule applied to what is still missing) instead of
    # the true code, which was computed against an undamaged canvas and cannot undo the damage.
    corrective_targets: bool = False
    # Two-step levels: at every full-resolution level, choose every other position first, then
    # the rest with those picks on the canvas. Positions chosen in one pass cannot see each
    # other, which is where doubled words come from; the second half can see the first.
    two_step: bool = False
    # Train two-step levels on a random half per example (each position chosen first with
    # probability 1/2) instead of every other position, so generation may pick the first half by
    # any rule, e.g. Mean-Field Parallel Decoding (arXiv 2606.15805).
    two_step_random: bool = False
    # Which levels are chosen in two passes: 0-based first and last, both included. None keeps
    # the full-resolution levels. The owner's phase 2 (2026-12-08) puts two passes on levels 8 to
    # 12 counted from 1, the 16- and 24-position levels included, and leaves the levels a
    # 12-level run never reaches at one pass.
    two_step_span: tuple[int, int] | None = None
    # Length fix: on a too-big SFT canvas the spare regions stay, and every level learns to fill
    # them with padding (level 1 with an all-PAD region's code) instead of level 1 trimming them
    # with BLANK. Generation then never trims and the answer ends at the first PAD, so a long
    # canvas costs padding instead of filler, and later levels can still move the end.
    pad_regions: bool = False
    # Rollout training (owner, 2026-11-30, both feeds and both targets as ablations): from this
    # 0-based level on, the input canvas holds the model's own greedy picks instead of true codes
    # with random swaps, so the fine levels train on the mistakes they will meet in generation.
    # "pass": every pick is made from the canvas with the true fine codes (one extra pass, mistakes
    # do not build on each other). "generate": each pick is made from the canvas built so far, as
    # at inference. Levels before rollout_from, the plan, stay true codes with random swaps.
    rollout: str = "off"
    rollout_from: int = 4
    # Grade each level after rollout_from on the code that best repairs the canvas it was given
    # (the rule corrective_targets uses) instead of the true code.
    rollout_repair: bool = False
    # Second trim (owner, 2026-11-28): this 0-based level gets its own BLANK, fired at a region's
    # first position to cut that region and every later one. Level 1 trims before any content
    # exists; by here the canvas holds three levels of it. In SFT the spare regions of a too-big
    # canvas reach this level holding what generation would put there: another answer's codes, or
    # (trim_sketch_share of the time) the model's own sketch of the levels before ("mix 1 and 2").
    trim_level: int | None = None
    trim_sketch_share: float = 0.5

    def __post_init__(self) -> None:
        _validate(self)

    @classmethod
    def for_tokenizer(cls, tokenizer: TokenizerConfig, **overrides) -> "GeneratorConfig":
        """A generator whose canvas layout matches `tokenizer` exactly."""
        base = cls(
            vocab_size=tokenizer.vocab_size,
            canvas_dim=tokenizer.dim,
            region_size=tokenizer.region_size,
            max_regions=tokenizer.max_regions,
            schedule=tokenizer.schedule,
            codebook_sizes=tokenizer.codebook_sizes,
            pad_id=tokenizer.pad_id,
            interpolate=tokenizer.interpolate,
            corruption=default_corruption(tokenizer.num_levels),
        )
        return replace(base, **overrides)

    @property
    def num_levels(self) -> int:
        return len(self.schedule)

    @property
    def group_sizes(self) -> tuple[int, ...]:
        """Tokens covered by one position at each level."""
        return tuple(self.region_size // positions for positions in self.schedule)

    @property
    def two_step_levels(self) -> tuple[int, ...]:
        """0-based levels chosen in two passes when two_step is on: two_step_span's levels, or
        the full-resolution ones without a span."""
        if not self.two_step:
            return ()
        if self.two_step_span is not None:
            return tuple(range(self.two_step_span[0], self.two_step_span[1] + 1))
        return tuple(k for k, positions in enumerate(self.schedule) if positions == self.region_size)

    @property
    def blank_id(self) -> int:
        """BLANK and MORE are two extra options at the end of level 1's menu."""
        return self.codebook_sizes[0]

    @property
    def more_id(self) -> int:
        return self.codebook_sizes[0] + 1

    @property
    def trim_blank_id(self) -> int | None:
        """The trim level's BLANK: one extra option past its codebook."""
        return None if self.trim_level is None else self.codebook_sizes[self.trim_level]

    def level_options(self, level: int) -> int:
        """Size of a 0-based level's menu: its codebook plus BLANK / MORE where they exist."""
        return self.codebook_sizes[level] + (2 if level == 0 else 1 if level == self.trim_level else 0)


def default_corruption(levels: int) -> tuple[float, ...]:
    """One rate per level except the last, sliding evenly from 65% down to 35%.

    Early levels are corrupted most and the average stays near 50%, the paper's pick; with four
    levels this is the 65 / 50 / 35 the design started from.
    """
    steps = levels - 1
    if steps <= 1:
        return (0.65,) * steps
    return tuple(round(0.65 - 0.30 * i / (steps - 1), 4) for i in range(steps))


def _validate(config: GeneratorConfig) -> None:
    if config.dim % config.heads or config.heads % config.kv_heads:
        raise ValueError("dim must divide into heads, and heads into kv_heads groups")
    if (config.dim // config.heads) % 2:
        raise ValueError("head size must be even for rotary positions")
    if len(config.codebook_sizes) != len(config.schedule):
        raise ValueError("need one codebook size per level")
    if len(config.corruption) != len(config.schedule) - 1:
        raise ValueError("need one corruption rate per level except the last")
    if any(not 0.0 <= rate <= 1.0 for rate in config.corruption):
        raise ValueError(f"corruption rates must be in [0, 1], got {config.corruption}")
    if not config.interpolate and any(config.region_size % positions for positions in config.schedule):
        raise ValueError("every schedule entry must divide region_size")
    if config.loss_weighting not in ("level", "code"):
        raise ValueError(f"loss_weighting must be 'level' or 'code', got {config.loss_weighting!r}")
    if config.word_loss_levels:
        if any(not 1 <= level < len(config.schedule) for level in config.word_loss_levels):
            raise ValueError(f"word_loss_levels are 0-based levels after level 1, got {config.word_loss_levels}")
        if config.word_loss_band < 0 or config.word_loss_skip <= 0 or config.word_loss_weight < 0:
            raise ValueError("word_loss_band and word_loss_weight cannot be negative and word_loss_skip must be positive")
        # Its weights are defined against "one level"; and it reads one block of logits per level
        # on a canvas of true codes, which the other training variants change.
        if config.loss_weighting != "level" or config.two_step or config.rollout != "off" or config.trim_level is not None:
            raise ValueError("the word loss needs level weighting and does not combine with two_step, rollout or trim_level")
    if config.rollout not in ("off", "pass", "generate"):
        raise ValueError(f"rollout must be 'off', 'pass' or 'generate', got {config.rollout!r}")
    if config.rollout == "off" and config.rollout_repair:
        raise ValueError("rollout_repair needs rollout 'pass' or 'generate'")
    if config.rollout != "off" and config.corruption_random:
        raise ValueError("rollout replaces the fine levels' corruption; it does not combine with corruption_random")
    if config.rollout != "off":
        # The last level's picks are never fed, so rolling out from it would change nothing.
        if not 1 <= config.rollout_from < len(config.schedule) - 1:
            raise ValueError(f"rollout_from must be a 0-based level after level 1 and before the last, got {config.rollout_from}")
        # Each of these changes what the canvas holds or what a level is graded on; kept apart so
        # a rollout run differs from the plain model in one thing.
        if config.corrective_targets or config.two_step or config.pad_regions or config.trim_level is not None:
            raise ValueError("rollout does not combine with corrective_targets, two_step, pad_regions or trim_level")
    if config.two_step_span is not None:
        if not config.two_step:
            raise ValueError("two_step_span needs two_step")
        first, last = config.two_step_span
        # Level 1 (0-based 0) carries BLANK and MORE, which are decided in one pass.
        if not 1 <= first <= last < len(config.schedule):
            raise ValueError(f"two_step_span must be 0-based first <= last, after level 1 and inside the schedule, got {config.two_step_span}")
    if config.trim_level is not None:
        if not 1 <= config.trim_level < len(config.schedule):
            raise ValueError(f"trim_level must be a 0-based level after level 1, got {config.trim_level}")
        # Spare regions are padded instead of trimmed there; corrective targets recompute the codes
        # the spare regions are filled with; two-step levels would need a second cut per pass.
        if config.pad_regions or config.corrective_targets:
            raise ValueError("trim_level does not combine with pad_regions or corrective_targets")
        if any(level <= config.trim_level for level in config.two_step_levels):
            raise ValueError("trim_level must come before every two-step level")
        if not 0.0 <= config.trim_sketch_share <= 1.0:
            raise ValueError(f"trim_sketch_share must be in [0, 1], got {config.trim_sketch_share}")
