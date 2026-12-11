from scripts.slot_errors import slot_stats


def test_slot_stats_tells_a_word_one_slot_off_from_a_wrong_word():
    reference = list(range(10, 34))
    # Tokens 5 to 8 written one slot late (so slot 5 repeats slot 4's token), slot 20 simply wrong.
    output = list(reference)
    output[5:9] = reference[4:8]
    output[20] = 999
    stats = slot_stats([(output, reference)], min_tokens=24)
    assert stats["answers"] == 1 and stats["tokens"] == 24
    assert stats["wrong"] == 5
    assert stats["wrong_one_off"] == 4  # the four shifted tokens; 999 is nowhere near
    assert stats["doubled"] == 1 and stats["doubled_on_reference"] == 1
    assert stats["right_in_slot"] == 19
    # Alignment forgives the shift: only the token pushed out and the wrong word are lost.
    assert stats["right_aligned"] == 22


def test_slot_stats_skips_answers_off_the_reference_grid():
    stats = slot_stats([([1, 2, 3], [1, 2, 3, 4]), ([1] * 5, [1] * 5)], min_tokens=4)
    assert stats["answers"] == 1 and stats["skipped"] == 1
