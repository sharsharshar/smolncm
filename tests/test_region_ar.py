import numpy as np

from smolncm.data.region_ar import region_examples


def test_region_examples_put_the_text_so_far_in_the_prompt():
    pad = 0
    answer = np.array([5, 6, 7, 8, 9, 0, 0, 0])  # 5 tokens in two regions of 4
    examples = region_examples(np.array([1, 2]), answer, region_size=4, max_regions=4, pad_id=pad)
    assert [p.tolist() for p, _ in examples] == [[1, 2], [1, 2, 5, 6, 7, 8]]
    assert [r.tolist() for _, r in examples] == [[5, 6, 7, 8], [9, 0, 0, 0]]


def test_an_answer_ending_on_a_region_edge_gets_an_all_pad_stop_region():
    examples = region_examples(np.array([1]), np.array([5, 6, 7, 8]), region_size=4, max_regions=4, pad_id=0)
    assert [r.tolist() for _, r in examples] == [[5, 6, 7, 8], [0, 0, 0, 0]]
    assert examples[-1][0].tolist() == [1, 5, 6, 7, 8]
    # At the region cap there is nothing left to stop, so no extra region.
    full = region_examples(np.array([1]), np.arange(1, 9), region_size=4, max_regions=2, pad_id=0)
    assert len(full) == 2


def test_generation_by_region_feeds_each_region_back_and_stops_at_padding(monkeypatch):
    import importlib

    from smolncm.generator.generate import Generation, GenerationSettings

    gen = importlib.import_module("smolncm.generator.generate")  # the package exports a function of the same name

    class Config:
        region_size, max_regions = 4, 4

    class Model:
        config = Config()

    prompts, outputs = [], [[5, 6, 7, 8], [9, 10]]

    def fake_one(model, tokenizer, prompt_ids, settings):
        assert settings.regions_override == 1 and settings.max_more == 0
        prompts.append(list(prompt_ids))
        tokens = outputs[len(prompts) - 1]
        return Generation(tokens, 1, 1, 0, 16)

    monkeypatch.setattr(gen, "_generate_one", fake_one)
    result = gen.generate(Model(), None, [1, 2], GenerationSettings(by_region=True, seed=3))
    assert prompts == [[1, 2], [1, 2, 5, 6, 7, 8]]
    assert result.tokens == [5, 6, 7, 8, 9, 10]
    assert (result.regions, result.level0_regions, result.generator_passes) == (2, 2, 32)
