from types import SimpleNamespace

import numpy as np

from smolncm.data.pairs import PairDataset, PairWriter
from smolncm.data.prepare_generator import chat_prompt, fill_sft
from smolncm.data.splitting import SplitConfig, sentence_starts, split_document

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


def test_many_parts_load_past_a_low_open_file_limit(tmp_path):
    # Each part keeps two memory maps (canvas, prompt) open per region count. The node's 250
    # parts needed ~8,000 open files against a default soft limit of 1,024.
    import os
    import resource

    for part in range(40):
        writer = PairWriter(region_size=8, max_regions=4)
        writer.add(np.arange(3), np.arange(8))
        writer.save(tmp_path / f"part-{part:03d}")
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (len(os.listdir("/proc/self/fd")) + 20, hard))
    try:
        assert len(PairDataset(tmp_path).groups) == 40
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


def test_sampled_batches_stay_within_the_token_budget_after_padding(tmp_path):
    # Batches are padded to their longest prompt, so sizing them by the mean prompt let a few
    # long prompts multiply the real batch ~8x (the first node run went out of memory).
    writer = PairWriter(region_size=8, max_regions=4)
    rng = np.random.default_rng(0)
    for _ in range(500):
        writer.add(np.arange(200 if rng.random() < 0.1 else 2), np.arange(8))
    writer.save(tmp_path)
    data = PairDataset(tmp_path)
    for _ in range(20):
        batch = data.sample(400, pad_id=0, rng=rng)
        assert batch.prompt.shape[0] * (batch.prompt.shape[1] + batch.canvas.shape[1]) <= 400


def test_sampled_batches_are_mostly_real_tokens(tmp_path):
    # Padding every row to the batch's longest prompt left batches ~40% real tokens on the
    # node, so the run saw far fewer tokens than its budget; similar lengths batch together.
    writer = PairWriter(region_size=8, max_regions=4)
    rng = np.random.default_rng(0)
    for _ in range(2000):
        writer.add(np.arange(int(rng.integers(0, 300))), np.arange(8))
    writer.save(tmp_path)
    data = PairDataset(tmp_path)
    real = padded = 0
    for _ in range(50):
        batch = data.sample(4000, pad_id=0, rng=rng)
        real += int(batch.prompt_len.sum()) + batch.canvas.numel()
        padded += batch.prompt.numel() + batch.canvas.numel()
    assert real / padded > 0.8
