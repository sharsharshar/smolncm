"""The inference loop: level 0 picks a size, level 1 sketches (BLANK trims, MORE grows),
levels 2..K refine, and the tokenizer's decoder writes the words."""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from smolncm.generator.model import LevelBlock, NCMGenerator
from smolncm.generator.teacher import half_chosen_canvas
from smolncm.tokenizer import NCMTokenizer


@dataclass(frozen=True)
class GenerationSettings:
    percentile: float = 0.7  # point of level 0's distribution to take as the canvas size
    regions_override: int | None = None  # skip level 0; max_regions reproduces fixed-L NCM
    more_growth: int = 2  # regions added each time MORE fires
    max_more: int = 3
    temperatures: tuple[float, ...] | None = None  # one per level; None means default_temperatures
    seed: int | None = None
    use_cache: bool = True  # compute the question once and reuse it at every level
    # Classifier-free guidance: 1.0 is off. Above it, every level's choice is pushed toward what
    # the question adds over an empty prompt, at the cost of a second pass per level.
    guidance: float = 1.0
    # Write this many answers (seeds seed, seed + 1, ...) and keep the one the others agree with most.
    candidates: int = 1
    # Soft decisions (the NCM reference's soft_decisions): every level adds the softmax(logits /
    # soft_temperature)-weighted average of its codebook to the canvas instead of the picked entry,
    # and the words are decoded from that canvas. Picked ids still decide BLANK and MORE.
    soft_decisions: bool = False
    soft_temperature: float = 1.0  # separate from the sampling temperatures
    # The reference's penalized word picker, on the decoder's output, left to right. A word used
    # past its allowance loses frequency_penalty per extra use; frequency_deficit (only with an
    # allowance and a frequency penalty) favours words still under theirs, most at the start;
    # adjacency_penalty (strength, window = 1, decay = 1.0) docks the last `window` words by
    # strength * decay ** distance. frequency_allowance: each word's expected share of a canvas.
    frequency_penalty: float = 0.0
    frequency_deficit: float = 0.0
    adjacency_penalty: tuple[float, ...] = ()
    frequency_allowance: Tensor | None = None
    # Region-autoregressive baseline: write one region at a time, each a one-region canvas with the
    # question plus the text so far as its prompt, until a region holds a PAD.
    by_region: bool = False
    # Run only the first `levels` levels and decode from that canvas (None: all). The tokenizer was
    # trained with nested dropout, so its decoder reads a truncated canvas; this measures what a
    # shorter schedule would cost without retraining anything.
    levels: int | None = None
    # Two-step levels: which half is chosen first. "alternate" is every other position (what
    # two_step models train on); "mean_field" takes, per region, the half that Mean-Field Parallel
    # Decoding (arXiv 2606.15805) scores highest, which keeps look-alike positions apart;
    # "confidence" keeps, per region, the half of the first pass's picks with the highest
    # probability (MaskGIT's rule with two steps). Use the last two only with a two_step_random
    # model, whose second pass has seen arbitrary halves.
    two_step_select: str = "alternate"
    # pad_regions models only: "sample" lets each region's level-1 pick decide on its own whether it
    # is padding (the answer then ends at the first padded region); "map" picks one end point that
    # best fits every region's padding probability, then content regions never pick the PAD code.
    pad_stop: str = "sample"
    mean_field_rounds: int = 2  # the paper's default R
    # End detector (smolncm/generator/end_detector.py): reads the last pass and cuts the answer
    # after the region it picks. keep_end_features returns what it reads, to train one.
    end_detector: object | None = None
    keep_end_features: bool = False
    # Models with a trim level: let it cut (off: the same model with only level 1's trim).
    second_trim: bool = True
    # Diagnostic: true codes for the first levels, one (1, n) tensor each (the tokenizer's encoding of
    # the reference padded to whole regions). Generation starts after them, on a canvas of the true
    # size, so the score shows how much of the answer is decided by the levels that were given.
    oracle_ids: tuple[Tensor, ...] = ()
    # A left-to-right decoder (smolncm/tokenizer/causal_decoder.py) writes the words from the canvas
    # in place of the tokenizer's all-at-once decoder; with `levels` it finishes an earlier canvas.
    causal_decoder: object | None = None


@dataclass(frozen=True)
class Generation:
    tokens: list[int]  # the answer, cut at the first PAD
    level0_regions: int  # canvas size level 0 (or the override) asked for
    regions: int  # regions left after MORE and BLANK (pad_regions: regions the answer's text fills)
    more_fired: int
    generator_passes: int
    end_features: Tensor | None = None  # (kept regions, dim): the last pass averaged per region
    late_trimmed: int = 0  # regions the trim level cut after level 1 kept them
    decoder_steps: int = 0  # one-token steps a causal decoder took (0 with the tokenizer's own decoder)


@torch.no_grad()
def generate(
    model: NCMGenerator, tokenizer: NCMTokenizer, prompt_ids: Sequence[int], settings: GenerationSettings
) -> Generation:
    if settings.by_region:
        return _generate_by_region(model, tokenizer, prompt_ids, settings)
    if settings.candidates <= 1:
        return _generate_one(model, tokenizer, prompt_ids, settings)
    first = settings.seed or 0
    runs = [_generate_one(model, tokenizer, prompt_ids, replace(settings, seed=first + i)) for i in range(settings.candidates)]
    best = runs[most_agreed([run.tokens for run in runs])]
    return replace(best, generator_passes=sum(run.generator_passes for run in runs))


def _generate_by_region(
    model: NCMGenerator, tokenizer: NCMTokenizer, prompt_ids: Sequence[int], settings: GenerationSettings
) -> Generation:
    """level0_regions reports how many regions were written; candidates are not supported here."""
    config = model.config
    tokens: list[int] = []
    passes = written = 0
    while written < config.max_regions:
        seed = None if settings.seed is None else settings.seed + written
        out = _generate_one(model, tokenizer, [*prompt_ids, *tokens],
                            replace(settings, regions_override=1, max_more=0, by_region=False, seed=seed))
        tokens, passes, written = tokens + out.tokens, passes + out.generator_passes, written + 1
        if len(out.tokens) < config.region_size:
            break
    return Generation(tokens, written, max(1, -(-len(tokens) // config.region_size)), 0, passes)


def most_agreed(candidates: Sequence[Sequence[int]]) -> int:
    """Index of the candidate with the highest mean overlap (longest common subsequence, F1) with
    the others: the answer the model keeps coming back to, not a one-off."""
    def overlap(a: Sequence[int], b: Sequence[int]) -> float:
        if not a or not b:
            return 0.0
        previous = [0] * (len(b) + 1)
        for token in a:
            current = [0]
            for j, other in enumerate(b):
                current.append(previous[j] + 1 if token == other else max(previous[j + 1], current[j]))
            previous = current
        common = previous[-1]
        return 2 * common / (len(a) + len(b))

    scores = [sum(overlap(c, o) for j, o in enumerate(candidates) if j != i) for i, c in enumerate(candidates)]
    return max(range(len(candidates)), key=scores.__getitem__)


def guided(with_question: Tensor, without_question: Tensor, guidance: float) -> Tensor:
    """Log-probabilities moved from the empty-prompt prediction toward the prompted one, and past it."""
    conditional, blank = with_question.float().log_softmax(dim=-1), without_question.float().log_softmax(dim=-1)
    return blank + guidance * (conditional - blank)


def _generate_one(
    model: NCMGenerator, tokenizer: NCMTokenizer, prompt_ids: Sequence[int], settings: GenerationSettings
) -> Generation:
    config = model.config
    temperatures = settings.temperatures or default_temperatures(config.num_levels)
    if len(temperatures) != config.num_levels:
        raise ValueError(f"need one temperature per level ({config.num_levels})")
    settings = replace(settings, temperatures=temperatures)
    if settings.soft_decisions and not 0 < settings.soft_temperature < float("inf"):
        raise ValueError("soft_temperature must be finite and greater than zero")
    if len(settings.adjacency_penalty) > 3:
        raise ValueError("adjacency_penalty is (strength, window, decay)")
    levels = config.num_levels if settings.levels is None else settings.levels
    if not 1 <= levels <= config.num_levels:
        raise ValueError(f"levels must be 1..{config.num_levels}, got {levels}")
    device = tokenizer.embedding.weight.device
    rng = torch.Generator(device=device).manual_seed(settings.seed) if settings.seed is not None else None
    prompt = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
    prompt_len = torch.tensor([prompt.shape[1]], device=device)
    run = _Runner(model, prompt, prompt_len, settings.use_cache, settings.guidance)
    passes = 0

    quantizer = tokenizer.quantizer
    more_fired, codes = 0, None
    if settings.oracle_ids:
        # Diagnostic: the first levels are the reference's own codes; level 0 and the sketch never run.
        ids = [x.to(device) for x in settings.oracle_ids[:levels]]
        asked = regions = ids[0].shape[1] // config.schedule[0]
    else:
        if settings.regions_override is not None:
            regions = settings.regions_override
        else:
            probs = run([], with_level0=True).level0_logits.softmax(dim=-1)[0]
            regions, passes = percentile_regions(probs, settings.percentile), passes + 1
        asked = regions

        while True:
            allow_more = more_fired < settings.max_more and regions < config.max_regions
            (level1, level1_logits), passes = _sketch(run, config, regions, allow_more, settings, rng), passes + run.cost
            if allow_more and int(level1[-1]) == config.more_id:
                regions, more_fired = min(config.max_regions, regions + settings.more_growth), more_fired + 1
                continue
            break
        if config.pad_regions and settings.pad_stop == "map":
            pad_code = int(tokenizer.encode(torch.full((1, config.region_size), config.pad_id, device=device))[0][0, 0])
            level1 = map_stop_picks(level1_logits, pad_code, config.schedule[0], settings.temperatures[0], rng,
                                    banned=(config.blank_id, config.more_id))
        blank = (level1 == config.blank_id).nonzero()
        if len(blank):
            regions = int(blank[0]) // config.schedule[0]
        kept = regions * config.schedule[0]
        ids = [level1[:kept][None]]
        # Soft decisions carry each level's code mixture; None keeps today's hard path untouched.
        codes = [soft_codes(level1_logits[:kept], quantizer.codebook(0), settings.soft_temperature)[None]] if settings.soft_decisions else None

    late_trimmed = 0
    for level in range(len(ids), levels):
        so_far = quantizer.canvas_from_ids(ids) if codes is None else quantizer.canvas_from_codes(codes)
        logits = run.level(level, quantizer.down(level, so_far))
        if level == config.trim_level:
            logits = _trim_mask(logits, config, settings.second_trim)
        picked = _pick(logits, settings.temperatures[level], rng)
        passes += run.cost
        if level == config.trim_level:
            cut = (picked[:: config.schedule[level]] == config.trim_blank_id).nonzero()
            if len(cut):
                # Cut that region and every later one, at every level so far.
                late_trimmed, regions = regions - int(cut[0]), int(cut[0])
                ids = [x[:, : regions * config.schedule[k]] for k, x in enumerate(ids)]
                codes = None if codes is None else [x[:, : regions * config.schedule[k]] for k, x in enumerate(codes)]
                picked, logits = picked[: regions * config.schedule[level]], logits[: regions * config.schedule[level]]
        if level in config.two_step_levels:
            # Keep half the picks, then choose the rest with those on the canvas. The second pass
            # sees the hard picks even with soft decisions: that canvas is built by the training code.
            if settings.two_step_select == "mean_field":
                first = mean_field_first(logits, config.schedule[level], settings.mean_field_rounds)
            elif settings.two_step_select == "confidence":
                first = confidence_first(logits, picked, config.schedule[level])
            else:
                first = torch.arange(len(picked), device=picked.device) % 2 == 0
            second = run.level(level, half_chosen_canvas(tokenizer, level, so_far, picked[None], first), chosen=first)
            picked = torch.where(first, picked, _pick(second, settings.temperatures[level], rng))
            logits = torch.where(first[:, None], logits, second)
            passes += run.cost
        ids.append(picked[None])
        if codes is not None:
            codes.append(soft_codes(logits, quantizer.codebook(level), settings.soft_temperature)[None])

    decoder_steps = 0
    if settings.causal_decoder is not None:
        tokens = settings.causal_decoder.write(quantizer.canvas_from_ids(ids))
        decoder_steps = min(len(tokens), tokens.index(config.pad_id) + 1) if config.pad_id in tokens else len(tokens)
    else:
        word_logits = tokenizer.decode(ids) if codes is None else tokenizer.decoder(quantizer.canvas_from_codes(codes))
        if settings.frequency_penalty > 0 or settings.adjacency_penalty:
            tokens = penalized_argmax(word_logits[0], settings.frequency_penalty, settings.frequency_deficit,
                                      settings.adjacency_penalty, settings.frequency_allowance, config.pad_id).tolist()
        else:
            tokens = word_logits.argmax(dim=-1)[0].tolist()
    features = None
    if settings.end_detector is not None or settings.keep_end_features:
        from smolncm.generator.end_detector import region_means

        features = region_means(run.last_hidden, config.schedule[run.last_level])
    if settings.end_detector is not None:
        # Cut after the region the detector picks; a pick past the kept regions cuts nothing.
        keep = settings.end_detector.pick(features) + 1
        tokens, regions = tokens[: keep * config.region_size], min(regions, keep)
    end = tokens.index(config.pad_id) if config.pad_id in tokens else len(tokens)
    if config.pad_regions:
        regions = max(1, -(-end // config.region_size))  # the canvas is never trimmed; count what holds text
    return Generation(tokens[:end], asked, regions, more_fired, passes,
                      end_features=features if settings.keep_end_features else None, late_trimmed=late_trimmed,
                      decoder_steps=decoder_steps)


def default_temperatures(levels: int) -> tuple[float, ...]:
    """Sample the plan, pick the words: 1.0 / 0.8 / 0.5 for the first three levels, then greedy.

    Later levels fill in many positions at once, where independent samples would clash.
    """
    return ((1.0, 0.8, 0.5) + (0.0,) * levels)[:levels]


def percentile_regions(probs: Tensor, percentile: float) -> int:
    """Smallest region count whose running total of probability reaches `percentile`."""
    running = probs.cumsum(dim=0)
    # Rounding can leave the running total a hair under 1.0; never ask for more than exist.
    return min(len(probs), int((running < percentile).sum()) + 1)


class _Runner:
    """Runs one generator pass, reusing the question's cached keys/values when asked to."""

    def __init__(self, model, prompt: Tensor, prompt_len: Tensor, use_cache: bool, guidance: float = 1.0) -> None:
        self.model, self.prompt, self.prompt_len = model, prompt, prompt_len
        self.cache = model.encode_prompt(prompt, prompt_len) if use_cache else None
        self.guidance = guidance
        # The same passes with an empty prompt, as in the ~10% of pretraining examples that had none.
        self.blank = _Runner(model, prompt[:, :0], torch.zeros_like(prompt_len), use_cache) if guidance != 1.0 else None
        self.cost = 1 if self.blank is None else 2  # generator passes per level

    def __call__(self, blocks, with_level0: bool):
        if self.cache is not None:
            return self.model(None, None, blocks, with_level0, cache=self.cache)
        return self.model(self.prompt, self.prompt_len, blocks, with_level0)

    def level(self, level: int, canvas: Tensor, chosen: Tensor | None = None) -> Tensor:
        valid = torch.ones(canvas.shape[:2], dtype=torch.bool, device=canvas.device)
        out = self([LevelBlock(level, canvas, valid, chosen)], with_level0=False)
        logits = out.level_logits[0][0]
        # The end detector reads the last pass of the answer; keep it (with its level) until replaced.
        self.last_hidden, self.last_level = (out.hidden[0][0] if out.hidden else None), level
        if self.blank is None:
            return logits
        return guided(logits, self.blank.level(level, canvas, chosen), self.guidance)


def _sketch(run: _Runner, config, regions, allow_more, settings, rng) -> tuple[Tensor, Tensor]:
    """Level 1's picks (n,) and the masked logits they came from."""
    canvas = torch.zeros(1, regions * config.schedule[0], config.canvas_dim, device=run.prompt.device)
    logits = run.level(0, canvas).clone()
    # MORE only ever belongs in the last position; BLANK in the first would leave no answer.
    logits[:-1, config.more_id] = float("-inf")
    if not allow_more:
        logits[-1, config.more_id] = float("-inf")
    logits[: config.schedule[0], config.blank_id] = float("-inf")
    if config.pad_regions:
        logits[:, config.blank_id] = float("-inf")  # trained to pad spare regions, never to trim them
    return _pick(logits, settings.temperatures[0], rng), logits


def _trim_mask(logits: Tensor, config, allowed: bool) -> Tensor:
    """The trim level's BLANK only counts at a region's first position, never in the first region
    (that would leave no answer), and not at all when the second trim is switched off."""
    logits = logits.clone()
    per = config.schedule[config.trim_level]
    banned = torch.arange(len(logits), device=logits.device) % per != 0
    banned[:per] = True
    logits[banned if allowed else slice(None), config.trim_blank_id] = float("-inf")
    return logits


def monotone_stop(p_pad: Tensor) -> int:
    """Number of content regions r (1..R) that best explains every region at once: regions before r
    are content and the rest padding, scored by sum log(1 - p) before r plus sum log p from r on."""
    p = p_pad.double().clamp(1e-12, 1 - 1e-12)
    keep, drop = torch.log1p(-p), torch.log(p)
    before = torch.cumsum(keep, 0)  # before[r - 1]: regions 0..r-1 kept
    after = torch.flip(torch.cumsum(torch.flip(drop, [0]), 0), [0])  # after[r]: regions r.. padded
    scores = before + torch.cat([after[1:], after.new_zeros(1)])
    return int(scores.argmax()) + 1


def map_stop_picks(logits: Tensor, pad_code: int, per_region: int, temperature: float,
                   rng: torch.Generator | None, banned: Sequence[int] = ()) -> Tensor:
    """Level-1 picks with one end point instead of one independent pad decision per region: the
    monotone_stop cut from each region's probability of the all-PAD code, then content regions
    choose among the other codes (and `banned` options) and the rest get the PAD code."""
    p_pad = logits.float().softmax(dim=-1)[::per_region, pad_code]
    regions = monotone_stop(p_pad)
    content = logits.clone()
    content[:, [pad_code, *banned]] = float("-inf")
    picks = _pick(content, temperature, rng)
    region_of = torch.arange(len(picks), device=picks.device) // per_region
    return torch.where(region_of < regions, picks, torch.full_like(picks, pad_code))


def mean_field_first(logits: Tensor, per_region: int, rounds: int = 2) -> Tensor:
    """(n, options) -> (n,) bool: the half of each region to choose first.

    Mean-Field Parallel Decoding (arXiv 2606.15805, Algorithm 1): confidence c_i is the log-margin
    between the top two options; D_ij = 1 - JSD(p_i, p_j) / ln 2, normalized by its maximum, with
    D_ii = 0; q = sigmoid(c), then `rounds` times q = sigmoid(c - D q). The paper commits q >= 0.95;
    here the second pass always takes the rest, so each region keeps its top half by q instead.
    Pairs are only formed inside a region: regions are written independently.
    """
    with torch.autocast(device_type=logits.device.type, enabled=False):
        log_p = logits.float().log_softmax(dim=-1).view(-1, per_region, logits.shape[-1])  # (R, k, V)
        top2 = log_p.topk(2, dim=-1).values
        c = top2[..., 0] - top2[..., 1]  # (R, k)
        p = log_p.exp()
        mix = (p[:, :, None] + p[:, None, :]) / 2  # (R, k, k, V)
        kl = lambda a, log_a: (a * (log_a - mix.clamp_min(1e-30).log())).sum(-1)  # noqa: E731
        jsd = (kl(p[:, :, None], log_p[:, :, None]) + kl(p[:, None, :], log_p[:, None, :])) / 2
        d = 1 - jsd / torch.log(torch.tensor(2.0))
        d = d * (1 - torch.eye(per_region, device=d.device))
        d = d / d.amax(dim=(1, 2), keepdim=True).clamp_min(1e-12)
        q = torch.sigmoid(c)
        for _ in range(rounds):
            q = torch.sigmoid(c - (d @ q[..., None])[..., 0])
        keep = q.topk((per_region + 1) // 2, dim=-1).indices
        first = torch.zeros_like(q, dtype=torch.bool).scatter_(1, keep, True)
    return first.view(-1)


def confidence_first(logits: Tensor, picked: Tensor, per_region: int) -> Tensor:
    """(n, options), (n,) picked IDs -> (n,) bool: the half of each region to keep from the first
    pass, the positions whose picked code has the highest probability.

    Taken per region, as mean_field_first does: regions are written independently, and a global
    cut could leave one region with nothing kept for its second pass to read.
    """
    with torch.autocast(device_type=logits.device.type, enabled=False):
        probs = logits.float().softmax(dim=-1).gather(1, picked[:, None])[:, 0].view(-1, per_region)
        keep = probs.topk((per_region + 1) // 2, dim=-1).indices
        first = torch.zeros_like(probs, dtype=torch.bool).scatter_(1, keep, True)
    return first.view(-1)


def soft_codes(logits: Tensor, codebook: Tensor, soft_temperature: float) -> Tensor:
    """(n, options) -> (n, d): the softmax(logits / soft_temperature)-weighted codebook average.

    Options past the codebook (level 1's BLANK and MORE) have no vector; the kept positions
    picked real codes, so the mixture is taken over real codes only (renormalized).
    """
    with torch.autocast(device_type=logits.device.type, enabled=False):
        probs = (logits[:, : codebook.shape[0]].float() / soft_temperature).softmax(dim=-1)
        return probs @ codebook.float()


def penalized_argmax(
    logits: Tensor,
    frequency: float,
    deficit: float,
    adjacency: Sequence[float],
    allowance: Tensor | None,
    stop_id: int | None,
) -> Tensor:
    """(L, vocab) -> (L,) word IDs, picked left to right as the NCM reference's token picker does.

    Each position: subtract frequency * (uses so far past the allowance), add deficit * (share of
    the canvas still ahead) * (uses still missing), subtract strength * decay ** distance for each
    of the last `window` words, then take the best. allowance is a per-word share; times the
    canvas length it is that word's expected count. Positions after stop_id are filled with it,
    since the answer ends at the first PAD and later picks never change it.
    """
    length, vocab = logits.shape
    logits = logits.double()
    allow = allowance.to(logits)[:vocab] * length if allowance is not None else None
    strength = adjacency[0] if adjacency else 0.0
    window = int(adjacency[1]) if len(adjacency) > 1 else 1
    decay = adjacency[2] if len(adjacency) > 2 else 1.0
    counts = torch.zeros(vocab, dtype=torch.float64, device=logits.device)
    out = torch.full((length,), stop_id if stop_id is not None else 0, dtype=torch.long, device=logits.device)
    history: list[int] = []
    for position in range(length):
        step = logits[position].clone()
        # As in the reference, the deficit only acts alongside a frequency penalty.
        if frequency > 0:
            step -= frequency * ((counts - allow).clamp_min(0.0) if allow is not None else counts)
            if deficit > 0 and allow is not None:
                step += deficit * ((length - position) / length) * (allow - counts).clamp_min(0.0)
        for distance, word in enumerate(reversed(history[-window:] if window > 0 else [])):
            step[word] -= strength * decay**distance
        if stop_id is not None:
            # PAD fills most of a training canvas, so its allowance is huge and the deficit would
            # end every answer at once; where the answer stops stays the model's own call.
            step[stop_id] = logits[position, stop_id]
        word = int(step.argmax())
        out[position] = word
        if word == stop_id:
            break
        history.append(word)
        counts[word] += 1
    return out


def _pick(logits: Tensor, temperature: float, rng: torch.Generator | None) -> Tensor:
    """(n, options) -> (n,) IDs: most likely at temperature 0, otherwise sampled."""
    if temperature <= 0:
        return logits.argmax(dim=-1)
    probs = (logits.float() / temperature).softmax(dim=-1)
    return torch.multinomial(probs, 1, generator=rng)[:, 0]
