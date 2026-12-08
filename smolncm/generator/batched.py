"""Answer several questions in one batch, to time NCM the way a server would run it.

generate() answers one question. Here every row keeps its own canvas size: level 0, MORE and
BLANK act per row, and the rows share each generator pass through the `valid` mask. The
tokenizer's decoder reads across regions and takes no mask, so rows are decoded in groups of
equal size. Only the default decoding path is covered (no guidance, candidates, two-step levels,
soft decisions, penalties, end detector or causal decoder).
"""

from collections.abc import Sequence
import torch

from smolncm.generator.generate import Generation, GenerationSettings, _pick, default_temperatures, percentile_regions
from smolncm.generator.model import LevelBlock, NCMGenerator, PromptCache
from smolncm.tokenizer import NCMTokenizer


def _unsupported(config, settings: GenerationSettings) -> str | None:
    if config.two_step_levels or config.pad_regions or config.trim_level is not None:
        return "two-step, pad_regions and trim-level models"
    if settings.guidance != 1.0 or settings.candidates > 1 or settings.soft_decisions or settings.by_region:
        return "guidance, candidates, soft decisions and by-region writing"
    if settings.frequency_penalty > 0 or settings.adjacency_penalty or settings.oracle_ids:
        return "word-picker penalties and oracle codes"
    if settings.end_detector is not None or settings.keep_end_features or settings.causal_decoder is not None:
        return "end detectors and causal decoders"
    return None


def _rows(cache: PromptCache, rows: Sequence[int]) -> PromptCache:
    index = torch.tensor(list(rows), device=cache.prompt_len.device)
    return PromptCache(cache.prompt_len[index], cache.width, tuple(k[index] for k in cache.keys),
                       tuple(v[index] for v in cache.values))


def _valid(regions: Sequence[int], per_region: int, width: int, device) -> torch.Tensor:
    sizes = torch.tensor([r * per_region for r in regions], device=device)
    return torch.arange(width, device=device)[None] < sizes[:, None]


@torch.no_grad()
def generate_batch(model: NCMGenerator, tokenizer: NCMTokenizer, prompts: Sequence[Sequence[int]],
                   settings: GenerationSettings, seeds: Sequence[int | None] | None = None) -> list[Generation]:
    """One Generation per prompt. Row b with seeds[b] makes the picks generate() makes with that
    seed, so batching changes speed and not the answers (up to floating-point ties)."""
    config = model.config
    problem = _unsupported(config, settings)
    if problem:
        raise ValueError(f"generate_batch does not cover {problem}")
    temperatures = settings.temperatures or default_temperatures(config.num_levels)
    if len(temperatures) != config.num_levels:
        raise ValueError(f"need one temperature per level ({config.num_levels})")
    levels = config.num_levels if settings.levels is None else settings.levels
    if not 1 <= levels <= config.num_levels:
        raise ValueError(f"levels must be 1..{config.num_levels}, got {levels}")
    device = tokenizer.embedding.weight.device
    batch = len(prompts)
    seeds = list(seeds) if seeds is not None else [settings.seed] * batch
    rngs = [None if s is None else torch.Generator(device=device).manual_seed(s) for s in seeds]

    prompt_len = torch.tensor([len(p) for p in prompts], device=device)
    prompt = torch.zeros(batch, int(prompt_len.max()), dtype=torch.long, device=device)
    for b, p in enumerate(prompts):
        prompt[b, : len(p)] = torch.tensor(list(p), dtype=torch.long, device=device)
    cache = model.encode_prompt(prompt, prompt_len)
    passes = [0] * batch

    if settings.regions_override is not None:
        regions = [settings.regions_override] * batch
    else:
        # float(): under bf16 autocast the running total that picks the percentile would lose precision.
        probs = model(None, None, [], True, cache=cache).level0_logits.float().softmax(dim=-1)
        regions = [percentile_regions(probs[b], settings.percentile) for b in range(batch)]
        passes = [1] * batch
    asked = list(regions)

    # Level 1, rerun only for the rows that fired MORE, each on its grown canvas.
    first = config.schedule[0]
    more, level1 = [0] * batch, [None] * batch
    todo = list(range(batch))
    while todo:
        width = max(regions[b] for b in todo) * first
        canvas = torch.zeros(len(todo), width, config.canvas_dim, device=device)
        block = LevelBlock(0, canvas, _valid([regions[b] for b in todo], first, width, device))
        logits = model(None, None, [block], False, cache=cache if len(todo) == batch else _rows(cache, todo)).level_logits[0]
        again = []
        for i, b in enumerate(todo):
            row = logits[i, : regions[b] * first].clone()
            allow = more[b] < settings.max_more and regions[b] < config.max_regions
            # The same masks as generate(): MORE only in the last position, no BLANK in the first region.
            row[:-1, config.more_id] = float("-inf")
            if not allow:
                row[-1, config.more_id] = float("-inf")
            row[:first, config.blank_id] = float("-inf")
            picked = _pick(row, temperatures[0], rngs[b])
            passes[b] += 1
            if allow and int(picked[-1]) == config.more_id:
                regions[b], more[b] = min(config.max_regions, regions[b] + settings.more_growth), more[b] + 1
                again.append(b)
            else:
                level1[b] = picked
        todo = again
    for b in range(batch):
        blank = (level1[b] == config.blank_id).nonzero()
        if len(blank):
            regions[b] = int(blank[0]) // first
        level1[b] = level1[b][: regions[b] * first]

    widest = max(regions)
    ids = [torch.zeros(batch, widest * first, dtype=torch.long, device=device)]
    for b in range(batch):
        ids[0][b, : len(level1[b])] = level1[b]
    quantizer = tokenizer.quantizer
    for level in range(1, levels):
        per_region = config.schedule[level]
        valid = _valid(regions, per_region, widest * per_region, device)
        # Regions are independent in the tokenizer, so the zeros in a row's spare regions never
        # reach its real ones, and the mask keeps the generator from reading them.
        canvas = quantizer.down(level, quantizer.canvas_from_ids(ids))
        logits = model(None, None, [LevelBlock(level, canvas, valid)], False, cache=cache).level_logits[0]
        if temperatures[level] <= 0:
            picked = logits.argmax(dim=-1)
        else:
            picked = torch.zeros(batch, widest * per_region, dtype=torch.long, device=device)
            for b in range(batch):
                picked[b, : regions[b] * per_region] = _pick(logits[b, : regions[b] * per_region], temperatures[level], rngs[b])
        ids.append(picked.masked_fill(~valid, 0))
        passes = [p + 1 for p in passes]

    out: list[Generation | None] = [None] * batch
    for size in sorted(set(regions)):
        rows = [b for b in range(batch) if regions[b] == size]
        index = torch.tensor(rows, device=device)
        words = tokenizer.decode([x[index, : size * config.schedule[k]] for k, x in enumerate(ids)]).argmax(dim=-1)
        for i, b in enumerate(rows):
            tokens = words[i].tolist()
            end = tokens.index(config.pad_id) if config.pad_id in tokens else len(tokens)
            out[b] = Generation(tokens[:end], asked[b], regions[b], more[b], passes[b])
    return out

