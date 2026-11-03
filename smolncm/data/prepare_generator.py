"""Build the generator's data: (prompt, canvas) pairs from documents, and SFT question/answer pairs."""

from collections.abc import Callable, Iterator, Sequence

import numpy as np
from tokenizers import Tokenizer

from smolncm.data.chunking import pad_to_regions
from smolncm.data.pairs import PairWriter
from smolncm.data.sources import iter_column
from smolncm.data.splitting import SplitConfig, sentence_starts, split_document

Reader = Callable[[str, str], Iterator[list]]


def chat_prompt(question: str) -> str:
    """SmolLM2's chat format, so the AR baseline and NCM read questions the same way."""
    return f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"


def first_exchange(messages: list[dict]) -> tuple[str, str] | None:
    question = next((m["content"] for m in messages if m.get("role") == "user" and m.get("content")), None)
    answer = next((m["content"] for m in messages if m.get("role") == "assistant" and m.get("content")), None)
    return (question, answer) if question and answer else None


def question_lengths(tokenizer: Tokenizer, files: Sequence[str], limit: int, read: Reader = iter_column) -> np.ndarray:
    """Token lengths of real SFT questions, for sampling pretraining prompt lengths."""
    lengths: list[int] = []
    for path in files:
        for values in read(path, "messages"):
            questions = [ex[0] for ex in map(first_exchange, values) if ex]
            lengths += [len(e.ids) for e in tokenizer.encode_batch(questions)]
            if len(lengths) >= limit:
                return np.array(lengths[:limit], dtype=np.int64)
    if not lengths:
        raise ValueError("no questions found to measure")
    return np.array(lengths, dtype=np.int64)


def fill_pretraining(
    files: Sequence[str],
    budget: int,
    tokenizer: Tokenizer,
    writer: PairWriter,
    lengths: np.ndarray,
    config: SplitConfig,
    rng: np.random.Generator,
    read: Reader = iter_column,
) -> tuple[int, int]:
    """Add (prompt, canvas) pairs from documents until `budget` canvas positions.

    Returns (positions added, documents used). Documents are read in file order and empty
    ones skipped, so the AR baseline can read exactly the same documents back (the last
    one may be only partly used here).
    """
    added = documents = 0
    for path in files:
        for texts in read(path, "text"):
            texts = [t for t in texts if t]
            for text, encoding in zip(texts, tokenizer.encode_batch(texts)):
                documents += 1
                starts = sentence_starts(text, encoding.offsets)
                for prompt, canvas in split_document(encoding.ids, starts, lengths, config, rng):
                    writer.add(prompt, canvas)
                    added += len(canvas)
                    if added >= budget:
                        return added, documents
    return added, documents


def fill_sft(
    files: Sequence[str],
    tokenizer: Tokenizer,
    writer: PairWriter,
    config: SplitConfig,
    read: Reader = iter_column,
    limit: int | None = None,
) -> tuple[int, int]:
    """Add every usable first exchange (or the first `limit`, for rehearsals). Answers longer than the canvas maximum and questions
    longer than max_prompt are skipped, not cut: a cut answer would teach level 0 that a
    full canvas means "ends mid-sentence". Returns (kept, skipped)."""
    kept = skipped = 0
    max_answer = config.region_size * config.max_regions
    for path in files:
        for values in read(path, "messages"):
            exchanges = [ex for ex in map(first_exchange, values) if ex]
            questions = tokenizer.encode_batch([chat_prompt(q) for q, _ in exchanges])
            answers = tokenizer.encode_batch([a for _, a in exchanges])
            for question, answer in zip(questions, answers):
                if len(answer.ids) > max_answer or len(question.ids) > config.max_prompt:
                    skipped += 1
                    continue
                canvas = pad_to_regions(answer.ids, config.region_size, config.max_regions, config.pad_id)
                writer.add(np.asarray(question.ids, dtype=np.uint16), canvas)
                kept += 1
                if limit is not None and kept >= limit:
                    return kept, skipped
    return kept, skipped
