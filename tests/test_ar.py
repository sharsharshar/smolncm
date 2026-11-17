"""AR baseline: same documents as NCM, SFT batches, and a tiny end-to-end run."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from smolncm.ar import ar_sft_batch
from smolncm.ar.sft import IGNORE, IM_END_ID, START_ID
from smolncm.ar.train import ARTrainConfig, train_ar
from smolncm.data.pairs import PairBatch, PairWriter
from smolncm.data.prepare_ar import DocumentPlan, TokenWindows, plan_from_pairs, read_documents, save_tokens
from smolncm.data.prepare_generator import fill_pretraining
from smolncm.data.splitting import SplitConfig

DOCS = [["alpha beta.", "", "gamma delta!"], ["epsilon.", "zeta eta.", "theta."]]


def fake_tokenizer():
    def encode(text):
        ids = [ord(c) % 29 + 3 for c in text]
        return SimpleNamespace(ids=ids, offsets=[(i, i + 1) for i in range(len(text))])
    return SimpleNamespace(encode_batch=lambda texts: [encode(t) for t in texts])


def fake_read(path, column):
    assert column == "text"
    yield from DOCS


def test_ar_reads_exactly_the_documents_ncm_used(tmp_path):
    tokenizer = fake_tokenizer()
    writer = PairWriter(region_size=8, max_regions=4)
    config = SplitConfig(region_size=8, max_regions=4, max_prompt=16, empty_prompt_share=0.0)
    added, documents = fill_pretraining(["f"], 30, tokenizer, writer, np.array([4]), config, np.random.default_rng(0), read=fake_read)
    assert added >= 30 and documents == 2, "the budget runs out partway through the 5 documents"
    writer.save(tmp_path / "pairs" / "part", {"source_files": ["f"], "documents": documents})

    (plan,) = plan_from_pairs(tmp_path / "pairs")
    tokens = read_documents(plan, tokenizer, eos_id=0, read=fake_read)
    non_empty = [t for batch in DOCS for t in batch if t]
    expected = []
    for text in non_empty[:documents]:
        expected += tokenizer.encode_batch([text])[0].ids + [0]
    assert tokens.tolist() == expected


def test_plan_refuses_parts_without_a_document_count(tmp_path):
    PairWriter(region_size=8, max_regions=4).save(tmp_path / "old")
    with pytest.raises(ValueError):
        plan_from_pairs(tmp_path)


def test_token_windows_have_the_requested_shape(tmp_path):
    for name in ("a", "b"):
        save_tokens(np.arange(1, 200, dtype=np.uint16), tmp_path / name, DocumentPlan(name, ("f",), 1))
    windows = TokenWindows(tmp_path)
    assert windows.sample(5, 16, np.random.default_rng(0)).shape == (5, 16)
    batches = windows.fixed_batches(4, 16, count=2)
    assert len(batches) == 2 and batches[0].shape == (4, 16)


def test_sft_batch_grades_only_the_answer():
    pairs = PairBatch(torch.tensor([[7, 8, 9], [5, 0, 0]]), torch.tensor([3, 1]),
                      torch.tensor([[11, 12, 0, 0], [13, 14, 15, 16]]), regions=1)
    batch = ar_sft_batch(pairs, pad_id=0)
    assert batch.input_ids[0, :7].tolist() == [START_ID, 7, 8, 9, 11, 12, IM_END_ID]
    assert batch.labels[0, :7].tolist() == [IGNORE] * 4 + [11, 12, IM_END_ID]
    assert batch.attention_mask[0].sum() == 7 and (batch.labels[0, 7:] == IGNORE).all()
    blank = ar_sft_batch(pairs, pad_id=0, blank_prompt=True)
    assert blank.input_ids[1, :6].tolist() == [START_ID, 13, 14, 15, 16, IM_END_ID]


TINY = dict(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, max_position_embeddings=64)


def test_ar_pretraining_then_sft_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        save_tokens(rng.integers(3, 32, 400).astype(np.uint16), tmp_path / "ar" / split / "p", DocumentPlan("p", ("f",), 1))
        writer = PairWriter(region_size=8, max_regions=4)
        for _ in range(30):
            regions = int(rng.integers(1, 5))
            writer.add(rng.integers(3, 32, int(rng.integers(1, 8))), rng.integers(3, 32, regions * 8))
        writer.save(tmp_path / "sft" / split)

    config = ARTrainConfig(stage="pretrain", steps=3, tokens_per_batch=64, seq_len=16, warmup_steps=1,
                           log_every=1, eval_every=3, eval_tokens_per_batch=32, eval_batches=2)
    metrics = train_ar(config, tmp_path / "ar", tmp_path / "out-pretrain", "cpu", config_overrides=TINY)
    assert np.isfinite(metrics["loss"]) and "prompt_dependence" not in metrics

    sft = ARTrainConfig(stage="sft", steps=3, tokens_per_batch=128, warmup_steps=1, log_every=1, eval_every=3,
                        eval_tokens_per_batch=64)
    metrics = train_ar(sft, tmp_path / "sft", tmp_path / "out-sft", "cpu", init_from=tmp_path / "out-pretrain" / "model")
    assert np.isfinite(metrics["loss"]) and np.isfinite(metrics["prompt_dependence"])


def test_eval_batches_stay_inside_the_position_budget():
    # One long question pads every row of an evaluation batch to its width; 256 short answers
    # next to a 1,000-token question asked for 48 GB of logits on a 45 GB card.
    from smolncm.ar.sft import first_rows_within

    pairs = PairBatch(prompt=torch.ones(8, 100, dtype=torch.long), prompt_len=torch.tensor([100] + [3] * 7),
                      canvas=torch.full((8, 4), 5), regions=1)
    batch = first_rows_within(ar_sft_batch(pairs, pad_id=0), max_positions=320)
    assert batch.input_ids.shape == batch.labels.shape == batch.attention_mask.shape
    assert batch.input_ids.shape[0] == 3 and batch.input_ids.numel() <= 320
    assert first_rows_within(ar_sft_batch(pairs, pad_id=0), max_positions=10).input_ids.shape[0] == 1
