"""NCM vs AR benchmark pieces: answer one question with each model, score it, summarize.

Speed is measured per answer at batch size 1, the setting where a user waits for a reply.
"passes" counts model forward passes: NCM's grow with its hierarchy, AR's with answer length.
"""

import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import torch

from smolncm.ar.sft import IM_END_ID, START_ID
from smolncm.generator.generate import GenerationSettings, generate

_WORD = re.compile(r"\w+")


@dataclass(frozen=True)
class Answer:
    model: str  # "ncm" or "ar"
    question_id: int
    text: str
    reference_tokens: int
    tokens: int
    seconds: float
    passes: int
    rouge_l: float
    regions: int | None = None  # NCM: regions kept after BLANK and MORE
    level0_regions: int | None = None  # NCM: what level 0 asked for
    more_fired: int | None = None
    hit_limit: bool = False  # AR: ran out of new tokens before im_end
    late_trimmed: int | None = None  # NCM with a trim level: regions it cut after level 1 kept them


def rouge_l(candidate: str, reference: str) -> float:
    """ROUGE-L F1 on lowercase words: the longest common subsequence against both lengths."""
    return rouge_l_parts(candidate, reference)[2]


def rouge_l_parts(candidate: str, reference: str) -> tuple[float, float, float]:
    """ROUGE-L (precision, recall, F1). Precision falls when an answer runs long, recall when it
    is cut short, so the two separate a length failure from a content failure."""
    a, b = _WORD.findall(candidate.lower()), _WORD.findall(reference.lower())
    if not a or not b:
        return 0.0, 0.0, 0.0
    previous = [0] * (len(b) + 1)
    for word in a:
        current = [0]
        for j, other in enumerate(b):
            current.append(previous[j] + 1 if word == other else max(previous[j + 1], current[j]))
        previous = current
    common = previous[-1]
    if common == 0:
        return 0.0, 0.0, 0.0
    precision, recall = common / len(a), common / len(b)
    return precision, recall, 2 * precision * recall / (precision + recall)


def repetition(text: str) -> dict[str, float]:
    """Share of words that repeat the word before them, and share of word bigrams already seen
    earlier in the same answer. ROUGE-L barely notices either, but readers do."""
    words = _WORD.findall(text.lower())
    if len(words) < 2:
        return {"doubled_words": 0.0, "repeated_bigrams": 0.0}
    doubled = sum(a == b for a, b in zip(words, words[1:])) / len(words)
    bigrams = list(zip(words, words[1:]))
    repeated = (len(bigrams) - len(set(bigrams))) / len(bigrams)
    return {"doubled_words": doubled, "repeated_bigrams": repeated}


def bootstrap_interval(values: Sequence[float], seed: int = 0, samples: int = 5000,
                       level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean: how much the score could move with a different
    draw of questions of the same size."""
    data = np.asarray(values, dtype=float)
    means = np.random.default_rng(seed).choice(data, size=(samples, len(data))).mean(axis=1)
    tail = (1 - level) / 2
    return float(np.quantile(means, tail)), float(np.quantile(means, 1 - tail))


def regions_needed(tokens: int, region_size: int) -> int:
    return max(1, -(-tokens // region_size))


def oracle_settings(base: GenerationSettings, reference_tokens: int, region_size: int,
                    max_regions: int) -> GenerationSettings:
    """`base` with level 0 replaced by the reference's true region count, to measure what a perfect
    length guess would be worth. MORE is off because the size is already right; BLANK stays on."""
    regions = min(max_regions, regions_needed(reference_tokens, region_size))
    return replace(base, regions_override=regions, max_more=0)


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def ncm_answer(model, tokenizer, prompt: Sequence[int], settings: GenerationSettings, device: str):
    """(Generation, seconds)."""
    _sync(device)
    start = time.perf_counter()
    out = generate(model, tokenizer, prompt, settings)
    _sync(device)
    return out, time.perf_counter() - start


@torch.no_grad()
def ar_answer(model, prompt: Sequence[int], max_new_tokens: int, device: str, repetition_penalty: float = 1.0,
              no_repeat_ngram: int = 0, temperature: float = 0.0, top_p: float = 1.0,
              seed: int | None = None) -> tuple[list[int], int, bool]:
    """Answer cut at im_end: (tokens, decode steps, hit the token limit). Greedy unless
    temperature > 0, which samples (nucleus top_p) under `seed` so a run can be repeated.

    The loop guards are Hugging Face's own (both count the prompt too); guards and sampling are
    off by default, as in every benchmark before they were added.
    """
    ids = torch.tensor([[START_ID, *prompt]], device=device)
    sampling = dict(do_sample=True, temperature=temperature, top_p=top_p, top_k=0) if temperature > 0 else dict(do_sample=False)
    if temperature > 0 and seed is not None:
        torch.manual_seed(seed)
    # The mask is given outright: the start token shares ID 0 with PAD, and generate() left to guess
    # hides every 0 as padding, so the model would answer without the start token it was trained with.
    out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens, eos_token_id=IM_END_ID,
                         pad_token_id=model.config.pad_token_id or 0, repetition_penalty=repetition_penalty,
                         no_repeat_ngram_size=no_repeat_ngram, **sampling)[0, ids.shape[1]:].tolist()
    if IM_END_ID in out:
        return out[: out.index(IM_END_ID)], out.index(IM_END_ID) + 1, False
    return out, len(out), len(out) >= max_new_tokens


def ar_batch_inputs(prompts: Sequence[Sequence[int]], device: str, pad_to: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """(ids, attention mask) for a batch: each prompt behind its start token, padded on the left
    to a common width rounded up to a multiple of pad_to."""
    rows = [[START_ID, *p] for p in prompts]
    width = -(-max(len(r) for r in rows) // pad_to) * pad_to
    ids = torch.zeros(len(rows), width, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for b, row in enumerate(rows):
        ids[b, width - len(row):] = torch.tensor(row, device=device)
        mask[b, width - len(row):] = 1
    return ids, mask


@torch.no_grad()
def ar_answers_batch(model, prompts: Sequence[Sequence[int]], max_new_tokens: int, device: str, pad_to: int = 1,
                     **generate_kwargs) -> list[tuple[list[int], int, bool]]:
    """Greedy answers for a batch, one (tokens, decode steps, hit the limit) per prompt, as
    ar_answer gives them one at a time. Prompts are padded on the left under an attention mask,
    so every row's last prompt token sits next to its first answer token; the model's positions
    are relative, so the padding does not move the answer. The batch runs until its longest
    answer ends. pad_to rounds the padded width up, so a compiled model sees few shapes."""
    ids, mask = ar_batch_inputs(prompts, device, pad_to)
    width = ids.shape[1]
    out = model.generate(ids, attention_mask=mask, max_new_tokens=max_new_tokens, eos_token_id=IM_END_ID,
                         pad_token_id=model.config.pad_token_id or 0, do_sample=False, **generate_kwargs)[:, width:].tolist()
    answers = []
    for tokens in out:
        if IM_END_ID in tokens:
            answers.append((tokens[: tokens.index(IM_END_ID)], tokens.index(IM_END_ID) + 1, False))
        else:
            answers.append((tokens, len(tokens), len(tokens) >= max_new_tokens))
    return answers


def timed_ar_answer(model, prompt, max_new_tokens: int, device: str, **guards):
    _sync(device)
    start = time.perf_counter()
    tokens, passes, hit_limit = ar_answer(model, prompt, max_new_tokens, device, **guards)
    _sync(device)
    return tokens, passes, hit_limit, time.perf_counter() - start


def summarize(answers: Sequence[Answer], region_size: int) -> dict:
    """Per-model means: quality, length fit, and cost."""
    summary = {}
    for model in sorted({a.model for a in answers}):
        rows = [a for a in answers if a.model == model]
        stats = {
            "n": len(rows),
            "rouge_l": float(np.mean([a.rouge_l for a in rows])),
            "length_ratio": float(np.mean([a.tokens / max(1, a.reference_tokens) for a in rows])),
            "mean_seconds": float(np.mean([a.seconds for a in rows])),
            "mean_passes": float(np.mean([a.passes for a in rows])),
            "hit_limit": float(np.mean([a.hit_limit for a in rows])),
        }
        if all(a.regions is not None for a in rows):
            error = [a.regions - regions_needed(a.reference_tokens, region_size) for a in rows]
            stats |= {
                "regions_exact": float(np.mean([e == 0 for e in error])),
                "regions_within_1": float(np.mean([abs(e) <= 1 for e in error])),
                "regions_mean_error": float(np.mean(error)),
                "more_fired": float(np.mean([(a.more_fired or 0) > 0 for a in rows])),
            }
        if any(a.late_trimmed for a in rows):
            stats |= {"second_trim_fired": float(np.mean([(a.late_trimmed or 0) > 0 for a in rows])),
                      "second_trim_regions": float(np.mean([a.late_trimmed or 0 for a in rows]))}
        summary[model] = stats
    return summary
