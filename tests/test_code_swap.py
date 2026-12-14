import numpy as np
import torch

from conftest import padded_answers
from scripts.code_swap import LevelCounts, question_counts, swap_counts
from smolncm.generator import GeneratorConfig, NCMGenerator
from smolncm.tokenizer import NCMTokenizer

TINY = dict(dim=32, layers=2, heads=4, kv_heads=2, ffn_dim=64, corruption=(0.5, 0.4, 0.3))


def tiny_tokenizer(config) -> NCMTokenizer:
    torch.manual_seed(0)
    tokenizer = NCMTokenizer(config).eval().requires_grad_(False)
    tokenizer.init_codebooks(padded_answers(config, batch=16, regions=4, seed=0))
    return tokenizer


def test_a_wrong_code_that_is_a_copy_of_the_true_one_changes_no_token(tiny_config):
    tokenizer = tiny_tokenizer(tiny_config)
    answer = padded_answers(tiny_config, batch=1, regions=2, seed=1)
    ids = tokenizer.encode(answer)
    level, slot = 2, 3
    true = int(ids[level][0, slot])
    twin = (true + 1) % tiny_config.codebook_sizes[level]
    # A second entry holding the same vector: a different code ID for the same canvas.
    tokenizer.quantizer.codebook(level)[twin] = tokenizer.quantizer.codebook(level)[true]
    picks = ids[level].clone()
    picks[0, slot] = twin
    real = torch.ones_like(answer, dtype=torch.bool)
    counts = swap_counts(tokenizer, answer, ids, level, picks, levels=4, real=real)
    assert counts["wrong"] == 1 and counts["covered"] == 8 // tiny_config.schedule[level]
    assert counts["changed"] == 0 and counts["harmless"] == 1 and counts["changed_repaired"] == 0


def test_a_far_wrong_code_changes_tokens_and_true_picks_change_none(tiny_config):
    tokenizer = tiny_tokenizer(tiny_config)
    answer = padded_answers(tiny_config, batch=1, regions=2, seed=2)
    ids = tokenizer.encode(answer)
    real = torch.ones_like(answer, dtype=torch.bool)
    same = swap_counts(tokenizer, answer, ids, 1, ids[1], levels=4, real=real)
    assert same["wrong"] == 0 and same["changed"] == 0 and same["changed_repaired"] == 0
    level, slot = 1, 0
    far = (int(ids[level][0, slot]) + 1) % tiny_config.codebook_sizes[level]
    tokenizer.quantizer.codebook(level)[far] = 50.0  # nothing the later true codes can outweigh
    picks = ids[level].clone()
    picks[0, slot] = far
    counts = swap_counts(tokenizer, answer, ids, level, picks, levels=4, real=real)
    assert counts["wrong"] == 1 and counts["changed"] > 0 and counts["harmless"] == 0
    assert counts["changed_in_span"] <= counts["covered"]
    # Tokens past the answer's end are not counted.
    none_real = swap_counts(tokenizer, answer, ids, level, picks, levels=4, real=torch.zeros_like(real))
    assert none_real["changed"] == 0 and none_real["covered"] == 0 and none_real["wrong_real"] == 0


def test_question_counts_grades_every_position_of_every_level(tiny_config):
    tokenizer = tiny_tokenizer(tiny_config)
    model = NCMGenerator(GeneratorConfig.for_tokenizer(tiny_config, **TINY)).eval()
    reference = padded_answers(tiny_config, batch=1, regions=3, seed=3)[0].tolist()
    reference = reference[: reference.index(0)] if 0 in reference else reference
    rows, length_nll = question_counts(model, tokenizer, [5, 6, 7], reference, levels=3, rng=np.random.default_rng(0))
    assert len(rows) == 3 and all(isinstance(row, LevelCounts) for row in rows) and length_nll > 0
    regions = -(-len(reference) // tiny_config.region_size)
    for level, row in enumerate(rows):
        assert row.positions == regions * tiny_config.schedule[level]
        assert 0 <= row.wrong <= row.positions and row.top5 >= row.positions - row.wrong
        assert row.nll > 0 and row.tokens == len(reference)
        for kind in ("model", "random", "nearest"):
            assert 0 <= row.swaps[kind]["harmless"] <= row.swaps[kind]["wrong_real"] <= row.wrong
            assert row.swaps[kind]["wrong"] == row.wrong  # controls sit on the model's wrong positions


def test_probe_nats_adds_up_by_level_and_group(tiny_config, tiny_generator_config):
    from scripts.probe_nats import probe_row, summarize

    tokenizer = tiny_tokenizer(tiny_config)
    torch.manual_seed(1)
    model = NCMGenerator(tiny_generator_config).eval()
    rows = []
    for seed in range(6):
        reference = padded_answers(tiny_config, batch=1, regions=2, seed=seed)[0]
        reference = reference[reference != tiny_config.pad_id].tolist()
        rows.append(probe_row(model, tokenizer, [3, 4, 5], reference, levels=4))
        assert rows[-1]["tokens"] == len(reference) and all(n > 0 for n in rows[-1]["nll"])
        assert all(0 <= w <= p for w, p in zip(rows[-1]["wrong"], rows[-1]["positions"]))
    summary = summarize(rows, resamples=200)
    total = sum(sum(r["nll"]) for r in rows) / sum(r["tokens"] for r in rows)
    assert abs(summary["all"]["nats_per_token"] - total) < 1e-9
    assert abs(sum(level["nats_per_token"] for level in summary["by_level"]) - total) < 1e-9
    assert abs(summary["levels_1_4"]["nats_per_token"] - total) < 1e-9  # four levels: all in the first group
    assert summary["all"]["low"] <= total <= summary["all"]["high"]
