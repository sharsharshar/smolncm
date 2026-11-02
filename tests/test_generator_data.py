from types import SimpleNamespace

import numpy as np

from ncm_llm.data.pairs import PairDataset, PairWriter
from ncm_llm.data.prepare_generator import chat_prompt, fill_sft
from ncm_llm.data.splitting import SplitConfig, sentence_starts, split_document

CONFIG = SplitConfig(region_size=8, max_regions=4, pad_id=0, max_prompt=64, empty_prompt_share=0.0)


def test_sentence_starts_follow_sentence_ends_and_newlines():
    text = "A b. C d! E\nF"
    offsets = [(0, 1), (1, 3), (3, 4), (4, 6), (6, 8), (8, 9), (9, 11), (11, 12), (12, 13)]
    assert sentence_starts(text, offsets).tolist() == [0, 3, 6, 8]


def split(question_length: int, config: SplitConfig = CONFIG, seed: int = 0):
    ids = np.arange(1, 301)
    starts = np.arange(0, 300, 10)
    return split_document(ids, starts, np.array([question_length]), config, np.random.default_rng(seed)), starts


def test_canvases_start_at_sentences_and_prompts_lead_right_into_them():
    pairs, starts = split(question_length=20)
    position = 0
    for i, (prompt, canvas) in enumerate(pairs):
        assert len(canvas) % CONFIG.region_size == 0 and len(canvas) <= 32
        text = canvas[canvas != CONFIG.pad_id]
        begin = int(text[0]) - 1  # token value - 1 is its position in the document
        assert begin in starts and begin >= position
        if i == 0:
            assert len(prompt) == 0, "nothing comes before the first canvas"
        else:
            assert len(prompt) > 0 and int(prompt[-1]) == begin, "prompt ends right before the canvas"
            assert int(prompt[0]) - 1 in starts, "prompt begins at a sentence start"
        position = begin + len(text)
    assert all(CONFIG.pad_id not in canvas for _, canvas in pairs[:-1]), "PAD only after the document ends"


def test_prompts_can_be_empty_or_capped():
    from dataclasses import replace

    pairs, _ = split(question_length=20, config=replace(CONFIG, empty_prompt_share=1.0))
    assert all(len(prompt) == 0 for prompt, _ in pairs)
    pairs, _ = split(question_length=1000, config=replace(CONFIG, max_prompt=15))
    assert all(len(prompt) <= 15 for prompt, _ in pairs)


def write_part(directory, seed, rows=30):
    rng = np.random.default_rng(seed)
    writer = PairWriter(region_size=8, max_regions=4)
    for _ in range(rows):
        regions = int(rng.integers(1, 5))
        writer.add(rng.integers(1, 30, int(rng.integers(0, 12))), rng.integers(1, 30, regions * 8))
    writer.save(directory)
    return writer


def test_pairs_round_trip_across_parts(tmp_path):
    first, second = write_part(tmp_path / "a", seed=0), write_part(tmp_path / "b", seed=1)
    data = PairDataset(tmp_path)
    assert data.canvas_tokens == first.canvas_tokens + second.canvas_tokens
    rng = np.random.default_rng(0)
    for _ in range(20):
        batch = data.sample(tokens_per_batch=64, pad_id=0, rng=rng)
        assert batch.canvas.shape[1] == batch.regions * 8
        assert batch.prompt.shape[0] == batch.canvas.shape[0] == len(batch.prompt_len)
        for row, length in enumerate(batch.prompt_len.tolist()):
            assert (batch.prompt[row, length:] == 0).all()
    assert sorted(b.regions for b in data.fixed_batches(64, pad_id=0)) == sorted({g.regions for g in data.groups})


def fake_tokenizer():
    encode = lambda text: SimpleNamespace(ids=[ord(c) % 29 + 1 for c in text])  # noqa: E731
    return SimpleNamespace(encode_batch=lambda texts: [encode(t) for t in texts])


def test_sft_keeps_chat_formatted_questions_and_skips_overlong_answers(tmp_path):
    short = [{"role": "user", "content": "hi?"}, {"role": "assistant", "content": "hello there"}]
    long = [{"role": "user", "content": "tell me"}, {"role": "assistant", "content": "x" * 40}]
    no_answer = [{"role": "user", "content": "anyone?"}]
    writer = PairWriter(region_size=8, max_regions=4)
    kept, skipped = fill_sft(["file"], fake_tokenizer(), writer, CONFIG, read=lambda path, column: iter([[short, long, no_answer]]))
    assert (kept, skipped) == (1, 1)
    writer.save(tmp_path)
    batch = PairDataset(tmp_path).fixed_batches(64, pad_id=0)[0]
    assert int(batch.prompt_len[0]) == len(chat_prompt("hi?"))
    assert batch.regions == 2 and (batch.canvas[0, len("hello there") :] == 0).all()
