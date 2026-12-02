import numpy as np
import pytest
import torch

from smolncm.ar import build_ar
from smolncm.ar.model import ar_config
from smolncm.bench import ar_answer
from smolncm.data.pairs import PairDataset, PairWriter
from smolncm.distill import ar_answers, load_teacher, same_length_batches, save_teacher_chunk, teacher_order, write_distilled


def _tiny_ar():
    torch.manual_seed(0)
    return build_ar(ar_config(vocab_size=16, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                              num_attention_heads=4, num_key_value_heads=2)).eval()


def test_a_batch_of_answers_equals_answering_one_at_a_time():
    model = _tiny_ar()
    prompts = [[5, 6, 7], [7, 6, 5], [9, 9, 3], [4, 8, 11], [3, 3, 3]]
    together = ar_answers(model, prompts, max_new_tokens=24, device="cpu")
    alone = [ar_answer(model, p, max_new_tokens=24, device="cpu") for p in prompts]
    assert [t for t, _ in together] == [t for t, _, _ in alone]
    assert [h for _, h in together] == [h for _, _, h in alone]
    assert all(2 not in t for t, _ in together), "IM_END stops an answer and is never part of it"


def test_a_batch_must_hold_prompts_of_one_length():
    with pytest.raises(ValueError, match="one length"):
        ar_answers(_tiny_ar(), [[5, 6], [5, 6, 7]], max_new_tokens=4, device="cpu")


def test_batches_hold_one_prompt_length_and_respect_both_caps():
    lengths = np.array([3, 9, 3, 3, 9, 3, 3, 40])
    batches = same_length_batches(lengths, max_rows=3, token_budget=100, max_new_tokens=8)
    assert sorted(int(i) for b in batches for i in b) == list(range(8)), "every row is answered once"
    for batch in batches:
        assert len(set(lengths[batch].tolist())) == 1
        assert len(batch) <= 3
        # One row always goes through, however long: skipping it would leave a hole in the set.
        assert len(batch) == 1 or len(batch) * (int(lengths[batch[0]]) + 1 + 8) <= 100
    assert max(len(b) for b in batches) == 3


def _pairs(tmp_path):
    writer = PairWriter(region_size=4, max_regions=3)
    writer.add(np.array([5, 6], dtype=np.uint16), np.array([7, 8, 0, 0], dtype=np.uint16))
    writer.add(np.array([9], dtype=np.uint16), np.array([7, 7, 7, 0], dtype=np.uint16))
    writer.add(np.array([4, 4, 4], dtype=np.uint16), np.array([8, 8, 8, 8, 9, 0, 0, 0], dtype=np.uint16))
    writer.save(tmp_path / "reference")
    return PairDataset(tmp_path / "reference")


def _rows(directory):
    data = PairDataset(directory)
    return sorted((g.prompts[g.offsets[r] : g.offsets[r + 1]].tolist(), g.canvas[r].tolist())
                  for g in data.groups for r in range(len(g.canvas)))


def test_teacher_answers_replace_the_references_and_looped_ones_fall_back(tmp_path):
    data = _pairs(tmp_path)
    order = teacher_order(data)
    assert [int(n) for n in order["length"]] == sorted(int(n) for n in order["length"]), "shortest questions first"
    # In teacher_order's order the questions are [9], [5, 6], [4, 4, 4]: a short answer, a loop, a long answer.
    answers = [([11, 12], False), ([13] * 12, True), ([14] * 9, False)]
    save_teacher_chunk(tmp_path / "teacher" / "answers-00000.npz", order["group"], order["row"], answers)
    teacher = load_teacher(tmp_path / "teacher")

    writer = PairWriter(region_size=4, max_regions=3)
    counts = write_distilled(data, teacher, writer, pad_id=0, looped="reference")
    writer.save(tmp_path / "kept")
    assert counts == {"teacher": 2, "reference": 1, "dropped": 0}
    assert _rows(tmp_path / "kept") == sorted([
        ([9], [11, 12, 0, 0]),
        ([5, 6], [7, 8, 0, 0]),  # the teacher ran to the limit here, so the dataset's answer stays
        ([4, 4, 4], [14] * 9 + [0] * 3),
    ])

    writer = PairWriter(region_size=4, max_regions=3)
    counts = write_distilled(data, teacher, writer, pad_id=0, looped="drop")
    writer.save(tmp_path / "dropped")
    assert counts == {"teacher": 2, "reference": 0, "dropped": 1}
    assert [p for p, _ in _rows(tmp_path / "dropped")] == sorted([[9], [4, 4, 4]])


def test_an_empty_teacher_answer_counts_as_unusable_and_a_missing_one_stops_the_build(tmp_path):
    data = _pairs(tmp_path)
    order = teacher_order(data)
    save_teacher_chunk(tmp_path / "teacher" / "answers-00000.npz", order["group"][:2], order["row"][:2],
                       [([], False), ([11], False)])
    teacher = load_teacher(tmp_path / "teacher")
    with pytest.raises(ValueError, match="1 of 3 questions have no teacher answer"):
        write_distilled(data, teacher, PairWriter(region_size=4, max_regions=3), pad_id=0, looped="reference")

    save_teacher_chunk(tmp_path / "teacher" / "answers-00001.npz", order["group"][2:], order["row"][2:], [([12, 0, 13], False)])
    writer = PairWriter(region_size=4, max_regions=3)
    counts = write_distilled(data, load_teacher(tmp_path / "teacher"), writer, pad_id=0, looped="reference")
    writer.save(tmp_path / "out")
    assert counts == {"teacher": 2, "reference": 1, "dropped": 0}
    # PAD marks the end of an answer on the canvas, so a teacher answer is cut where it wrote one.
    assert ([4, 4, 4], [12, 0, 0, 0]) in _rows(tmp_path / "out")
