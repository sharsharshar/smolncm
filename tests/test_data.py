from types import SimpleNamespace

import numpy as np
import pytest

from smolncm.data.buckets import BucketDataset, BucketWriter
from smolncm.data.chunking import chunk_document, pad_to_regions
from smolncm.data.prepare import SourcePlan, fill_from_source, plan_split
from smolncm.data.sources import first_answer

REGION, MAX_REGIONS, PAD = 8, 4, 0


def test_answer_is_padded_up_to_whole_regions():
    out = pad_to_regions([5, 6, 7, 8, 9, 10, 11, 12, 13, 14], REGION, MAX_REGIONS, PAD)
    assert out.tolist() == [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 0, 0, 0, 0, 0, 0]


def test_long_answer_is_truncated_to_max_regions():
    assert len(pad_to_regions(list(range(1, 100)), REGION, MAX_REGIONS, PAD)) == REGION * MAX_REGIONS


def test_document_pieces_are_whole_regions_and_keep_the_text_in_order():
    ids = list(range(1, 101))
    pieces = chunk_document(ids, REGION, MAX_REGIONS, PAD, np.random.default_rng(0))
    assert all(len(p) % REGION == 0 and len(p) <= REGION * MAX_REGIONS for p in pieces)
    assert all(PAD not in p for p in pieces[:-1])
    joined = np.concatenate(pieces)
    assert joined[joined != PAD].tolist() == ids


def test_first_answer_skips_user_turns():
    messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a1"},
                {"role": "assistant", "content": "a2"}]
    assert first_answer(messages) == "a1"
    assert first_answer([{"role": "user", "content": "q"}]) is None


def test_buckets_round_trip_and_batches_share_a_length(tmp_path):
    writer = BucketWriter(REGION, MAX_REGIONS)
    rng = np.random.default_rng(0)
    for _ in range(50):
        writer.add(pad_to_regions(rng.integers(1, 30, rng.integers(1, 33)).tolist(), REGION, MAX_REGIONS, PAD))
    counts = writer.save(tmp_path)

    data = BucketDataset(tmp_path)
    assert sum(counts.values()) == 50 and data.tokens == writer.tokens
    for _ in range(10):
        batch = data.sample(tokens_per_batch=64, rng=rng)
        assert batch.shape[1] % REGION == 0 and batch.shape[0] == max(1, 64 // batch.shape[1])
    assert len(data.fixed_batches(64)) == len(counts)


def test_writer_rejects_partial_regions():
    with pytest.raises(ValueError):
        BucketWriter(REGION, MAX_REGIONS).add(np.zeros(REGION + 1, dtype=np.uint16))


def test_split_budgets_add_up_and_val_is_held_out():
    train, val = plan_split("train", 1000, 0.2, 0.25), plan_split("val", 1000, 0.2, 0.25)
    assert [p.tokens for p in train] == [600, 200, 200]
    for train_plan, val_plan in zip(train, val):
        assert not set(train_plan.files) & set(val_plan.files)


def test_fill_stops_at_the_budget_and_uses_first_answers():
    tokenizer = SimpleNamespace(encode_batch=lambda texts: [SimpleNamespace(ids=[len(t)] * 12) for t in texts])
    conversations = [[{"role": "user", "content": "q"}, {"role": "assistant", "content": "abc"}]] * 10

    def read(path, column):
        assert column == "messages"
        yield conversations

    writer = BucketWriter(REGION, MAX_REGIONS)
    plan = SourcePlan("sft", ("file",), "messages", True, tokens=40)
    added = fill_from_source(plan, tokenizer, writer, PAD, np.random.default_rng(0), read=read)
    assert added == 48  # three 12-token answers, each padded to 16, the third crosses 40
    assert writer.tokens == 48
