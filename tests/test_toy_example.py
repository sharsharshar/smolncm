"""The hand exercise, run through the real quantizer.

Toy setup: one number per word (a=2, the=3, dog=4, cat=5, ran=6, mice=7, ate=8,
chased=9), one 4-token region, levels with 1, 2 and 4 positions.
"""

import pytest
import torch

from smolncm.tokenizer import MultiscaleQuantizer

MENUS = ([0.0, 3.0, 6.0, 9.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0])


def toy_quantizer() -> MultiscaleQuantizer:
    quantizer = MultiscaleQuantizer(dim=1, group_sizes=(4, 2, 1), codebook_sizes=(4, 3, 3))
    for level, menu in enumerate(MENUS):
        quantizer.set_codebook(level, torch.tensor(menu)[:, None])
    return quantizer


@pytest.mark.parametrize(
    ("sentence", "values", "expected_codes", "expected_canvases"),
    [
        (
            "the dog ate mice",
            [3, 4, 8, 7],
            ([6], [-2, 2], [-1, 0, 0, -1]),
            ([6, 6, 6, 6], [4, 4, 8, 8], [3, 4, 8, 7]),
        ),
        (
            "the cat chased mice",
            [3, 5, 9, 7],
            ([6], [-2, 2], [-1, 1, 1, -1]),
            ([6, 6, 6, 6], [4, 4, 8, 8], [3, 5, 9, 7]),
        ),
    ],
)
def test_hand_exercise(sentence, values, expected_codes, expected_canvases):
    quantizer = toy_quantizer()
    z = torch.tensor(values, dtype=torch.float)[None, :, None]

    encoding = quantizer(z)

    canvas = torch.zeros_like(z)
    for level, contribution in enumerate(encoding.contributions):
        menu = torch.tensor(MENUS[level])
        picked = menu[encoding.ids[level][0]].tolist()
        assert picked == expected_codes[level], f"{sentence}: level {level + 1} codes"
        canvas = canvas + contribution
        assert canvas[0, :, 0].tolist() == expected_canvases[level], f"{sentence}: canvas after level {level + 1}"


def test_stored_ids_are_menu_positions():
    encoding = toy_quantizer()(torch.tensor([3.0, 4.0, 8.0, 7.0])[None, :, None])
    assert [ids[0].tolist() for ids in encoding.ids] == [[2], [0, 2], [0, 1, 1, 0]]


def test_partial_canvas_decodes_like_the_exercise():
    quantizer = toy_quantizer()
    ids = quantizer(torch.tensor([3.0, 4.0, 8.0, 7.0])[None, :, None]).ids
    assert quantizer.canvas_from_ids(ids[:1])[0, :, 0].tolist() == [6, 6, 6, 6]
    assert quantizer.canvas_from_ids(ids[:2])[0, :, 0].tolist() == [4, 4, 8, 8]
