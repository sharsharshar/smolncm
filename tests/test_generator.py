"""Generator mechanics tests (DESIGN.md, "how we'll know it works")."""

import pytest
import torch

from conftest import padded_answers
from smolncm.generator import (
    GenerationSettings,
    GeneratorBatch,
    GeneratorOutput,
    LevelBlock,
    NCMGenerator,
    build_teacher_inputs,
    generate,
    generator_loss,
    teacher_forward,
)
from smolncm.generator.generate import percentile_regions
from smolncm.generator.layout import build_layout
from smolncm.generator.teacher import IGNORE
from smolncm.tokenizer import NCMTokenizer


def make_batch(config, true_regions, canvas_regions, prompt_lens, labeled=True, seed=0) -> GeneratorBatch:
    generator = torch.Generator().manual_seed(seed)
    batch, width = len(true_regions), max(max(true_regions), max(canvas_regions))
    region = config.region_size
    prompt = torch.randint(1, config.vocab_size, (batch, max(prompt_lens)), generator=generator)
    prompt = torch.where(torch.arange(prompt.shape[1]) < torch.tensor(prompt_lens)[:, None], prompt, config.pad_id)
    answer = torch.full((batch, width * region), config.pad_id)
    for row, regions in enumerate(true_regions):
        length = regions * region - int(torch.randint(0, region, (1,), generator=generator))
        answer[row, :length] = torch.randint(1, config.vocab_size, (length,), generator=generator)
    return GeneratorBatch(
        prompt=prompt,
        prompt_len=torch.tensor(prompt_lens),
        answer=answer,
        true_regions=torch.tensor(true_regions),
        canvas_regions=torch.tensor(canvas_regions),
        length_labeled=torch.full((batch,), labeled),
    )


@pytest.fixture
def tokenizer(tiny_config):
    torch.manual_seed(0)
    tok = NCMTokenizer(tiny_config).eval()
    tok.init_codebooks(padded_answers(tiny_config, batch=16, regions=4, seed=0))
    return tok


def segment_sees(layout, query: slice, key: slice) -> bool:
    return bool(layout.mask[0, query, key].any())


def test_mask_matches_the_grid():
    ones = lambda n: torch.ones(1, n, dtype=torch.bool)  # noqa: E731
    layout = build_layout(torch.tensor([3]), 3, True, [(4, ones(2)), (2, ones(4))])
    question, level0 = slice(0, 3), layout.level0
    first, second = layout.blocks
    assert layout.mask[0, question, question].all()
    for seen_by_question in (level0, first, second):
        assert not segment_sees(layout, question, seen_by_question)
    for segment in (level0, first, second):
        assert layout.mask[0, segment, question].all() and layout.mask[0, segment, segment].all()
    for a, b in ((level0, first), (first, second), (second, first), (first, level0)):
        assert not segment_sees(layout, a, b)


def test_padding_and_trimmed_positions_are_hidden():
    layout = build_layout(torch.tensor([2]), 3, False, [(1, torch.tensor([[True, False]]))])
    padded_prompt, dead = 2, layout.blocks[0].start + 1
    for key in (padded_prompt, dead):
        others = [q for q in range(layout.mask.shape[1]) if q != key]
        assert not layout.mask[0, others, key].any()


def test_positions_sit_in_the_middle_of_what_they_cover():
    blocks = [(32, torch.ones(1, 4)), (16, torch.ones(1, 8)), (1, torch.ones(1, 128))]
    layout = build_layout(torch.tensor([20]), 20, False, blocks)
    level1, level2, level4 = (layout.positions[0, s] for s in layout.blocks)
    assert level1.tolist() == [35.5, 67.5, 99.5, 131.5]
    assert level2[:2].tolist() == [27.5, 43.5]
    assert level4.tolist() == [float(p) for p in range(20, 148)]


def random_blocks(config, regions, seed):
    generator = torch.Generator().manual_seed(seed)
    blocks = []
    for level, per_region in enumerate(config.schedule):
        canvas = torch.randn(1, regions * per_region, config.canvas_dim, generator=generator)
        blocks.append(LevelBlock(level, canvas, torch.ones(1, regions * per_region, dtype=torch.bool)))
    return blocks


def test_blocks_are_isolated_from_each_other(tiny_generator_config):
    torch.manual_seed(0)
    model = NCMGenerator(tiny_generator_config).eval()
    prompt, prompt_len = torch.randint(1, 32, (1, 5)), torch.tensor([5])
    blocks = random_blocks(tiny_generator_config, regions=3, seed=1)
    before = model(prompt, prompt_len, blocks, with_level0=True)

    changed = list(blocks)
    changed[2] = LevelBlock(2, blocks[2].canvas + 1.0, blocks[2].valid)
    after = model(prompt, prompt_len, changed, with_level0=True)

    assert torch.equal(before.level0_logits, after.level0_logits)
    for level in (0, 1, 3):
        assert torch.equal(before.level_logits[level], after.level_logits[level]), f"level {level + 1} moved"
    assert not torch.equal(before.level_logits[2], after.level_logits[2])


def test_level1_positions_differ_even_with_an_empty_prompt(tiny_generator_config):
    # Regression: with no prompt and an empty canvas, every level-1 position used to produce
    # the same output, so regions could never get different gists.
    torch.manual_seed(0)
    model = NCMGenerator(tiny_generator_config).eval()
    empty_canvas = LevelBlock(0, torch.zeros(1, 3, tiny_generator_config.canvas_dim), torch.ones(1, 3, dtype=torch.bool))
    logits = model(torch.zeros(1, 0, dtype=torch.long), torch.tensor([0]), [empty_canvas], with_level0=False)
    level1 = logits.level_logits[0][0]
    assert (level1 - level1[0]).abs().max() > 1e-5


def test_changing_the_question_changes_every_level(tiny_generator_config):
    torch.manual_seed(0)
    model = NCMGenerator(tiny_generator_config).eval()
    blocks = random_blocks(tiny_generator_config, regions=2, seed=1)
    prompt_len = torch.tensor([5])
    before = model(torch.full((1, 5), 3), prompt_len, blocks, with_level0=True)
    after = model(torch.full((1, 5), 4), prompt_len, blocks, with_level0=True)
    assert not torch.allclose(before.level0_logits, after.level0_logits)
    for a, b in zip(before.level_logits, after.level_logits):
        assert not torch.allclose(a, b)


def test_teacher_labels_for_exact_blank_and_more(tiny_generator_config, tokenizer):
    config = tiny_generator_config
    batch = make_batch(config, true_regions=[2, 2, 3], canvas_regions=[2, 3, 2], prompt_lens=[4, 2, 3])
    inputs = build_teacher_inputs(batch, tokenizer, config, corrupt=False)
    codes = tokenizer.encode(batch.answer)
    level1 = inputs.labels[0]

    assert level1[0, :2].tolist() == codes[0][0, :2].tolist() and level1[0, 2] == IGNORE  # exact
    assert level1[1, :2].tolist() == codes[0][1, :2].tolist() and level1[1, 2] == config.blank_id
    assert level1[2, 0] == codes[0][2, 0] and level1[2, 1] == config.more_id and level1[2, 2] == IGNORE
    for level in range(1, config.num_levels):
        per_region = config.schedule[level]
        labels, valid = inputs.labels[level], inputs.valid[level]
        assert (labels[2] == IGNORE).all() and not valid[2].any(), "fine levels never learn from MORE"
        for row in (0, 1):  # both keep 2 regions; the third is padding or trimmed
            assert valid[row, : 2 * per_region].all() and not valid[row, 2 * per_region :].any()
    assert inputs.level0_labels.tolist() == [1, 1, 2]


def test_pad_regions_keep_too_big_canvases_whole_and_grade_their_padding(tiny_generator_config, tokenizer):
    from dataclasses import replace

    config = replace(tiny_generator_config, pad_regions=True)
    batch = make_batch(config, true_regions=[2, 2, 3], canvas_regions=[2, 3, 2], prompt_lens=[4, 2, 3])
    inputs = build_teacher_inputs(batch, tokenizer, config, corrupt=False)
    codes = tokenizer.encode(batch.answer)
    # The spare region is labeled with the code of an all-PAD region, never BLANK.
    assert inputs.labels[0][1].tolist() == codes[0][1].tolist() and config.blank_id not in inputs.labels[0]
    assert inputs.labels[0][2, 1] == config.more_id  # too small still asks for MORE
    for level in range(1, config.num_levels):
        per_region = config.schedule[level]
        labels, valid = inputs.labels[level], inputs.valid[level]
        assert valid[1].all() and labels[1].tolist() == codes[level][1].tolist(), "fine levels learn the padding"
        assert valid[0, : 2 * per_region].all() and not valid[0, 2 * per_region :].any()
        assert not valid[2].any(), "fine levels still never learn from MORE"


def test_corruption_changes_the_input_canvas_but_not_the_targets(tiny_generator_config, tokenizer):
    from dataclasses import replace

    config = replace(tiny_generator_config, corruption=(1.0, 1.0, 1.0))
    batch = make_batch(config, true_regions=[3], canvas_regions=[3], prompt_lens=[2])
    clean = build_teacher_inputs(batch, tokenizer, config, corrupt=False)
    damaged = build_teacher_inputs(batch, tokenizer, config, corrupt=True, generator=torch.Generator().manual_seed(0))
    assert not torch.allclose(clean.canvases[1], damaged.canvases[1])
    assert all(torch.equal(a, b) for a, b in zip(clean.labels, damaged.labels))


def test_tiny_generator_memorizes_a_few_examples(tiny_generator_config, tokenizer):
    torch.manual_seed(0)
    config = tiny_generator_config
    model = NCMGenerator(config).train()
    batch = make_batch(config, [1, 2, 3, 4, 2, 3, 4, 1], [1, 2, 3, 4, 2, 3, 4, 1], [3, 5, 0, 2, 4, 1, 6, 3], seed=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(250):
        loss = generator_loss(*teacher_forward(model, tokenizer, batch, corrupt=False)).total
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.eval()
    output, inputs = teacher_forward(model, tokenizer, batch, corrupt=False)
    for level, (logits, labels) in enumerate(zip(output.level_logits, inputs.labels)):
        graded = labels != IGNORE
        accuracy = (logits.argmax(-1)[graded] == labels[graded]).float().mean().item()
        assert accuracy > 0.95, f"level {level + 1} accuracy {accuracy:.2f}"
    assert torch.equal(output.level0_logits.argmax(-1), inputs.level0_labels)


class ScriptedModel:
    """Stands in for the generator: level 0 asks for a fixed size, level 1 returns scripted picks."""

    def __init__(self, config, level0_regions, sketches):
        self.config, self.level0_regions, self.sketches = config, level0_regions, list(sketches)

    def encode_prompt(self, prompt, prompt_len):
        return "cached question"

    def __call__(self, prompt, prompt_len, blocks, with_level0, cache=None, attention="sdpa"):
        if with_level0:
            logits = torch.full((1, self.config.max_regions), -10.0)
            logits[0, self.level0_regions - 1] = 10.0
            return GeneratorOutput(logits, ())
        block = blocks[0]
        count = block.canvas.shape[1]
        options = self.config.level_options(block.level)
        logits = torch.zeros(1, count, options)
        if block.level == 0:
            wanted = self.sketches.pop(0)
            assert len(wanted) == count, f"sketch for {len(wanted)} regions, canvas has {count}"
            logits[0, torch.arange(count), torch.tensor(wanted)] = 10.0
        return GeneratorOutput(None, (logits,))


GREEDY = GenerationSettings(percentile=0.5, temperatures=(0.0, 0.0, 0.0, 0.0))


def test_generation_grows_on_more_then_trims_on_blank(tiny_generator_config, tokenizer):
    config = tiny_generator_config
    model = ScriptedModel(config, level0_regions=2, sketches=[[5, config.more_id], [5, 6, config.blank_id, 7]])
    result = generate(model, tokenizer, [3, 4, 5], GREEDY)
    assert (result.level0_regions, result.more_fired, result.regions) == (2, 1, 2)
    assert result.generator_passes == 1 + 2 + (config.num_levels - 1)
    assert len(result.tokens) <= 2 * config.region_size


def test_pad_regions_never_trim_and_count_the_regions_the_answer_uses(tiny_generator_config, tokenizer):
    from dataclasses import replace

    config = replace(tiny_generator_config, pad_regions=True)
    model = ScriptedModel(config, level0_regions=3, sketches=[[5, config.blank_id, config.blank_id]])
    result = generate(model, tokenizer, [3, 4, 5], GREEDY)
    assert result.level0_regions == 3
    # No BLANK, so every fine level runs on all three regions; regions counts what holds text.
    assert result.generator_passes == 1 + 1 + (config.num_levels - 1)
    assert result.regions == max(1, -(-len(result.tokens) // config.region_size)) <= 3


def test_generation_can_stop_after_the_first_levels(tiny_generator_config, tokenizer):
    from dataclasses import replace

    import pytest

    config = tiny_generator_config
    model = ScriptedModel(config, level0_regions=2, sketches=[[5, 6]])
    result = generate(model, tokenizer, [3, 4], replace(GREEDY, levels=2))
    assert result.generator_passes == 1 + 1 + 1  # level 0, level 1, level 2; later levels skipped
    assert len(result.tokens) <= 2 * config.region_size
    with pytest.raises(ValueError):
        generate(model, tokenizer, [3], replace(GREEDY, levels=config.num_levels + 1))


def test_monotone_stop_picks_the_most_likely_single_cut():
    from smolncm.generator.generate import monotone_stop

    # P(region is padding): the end most consistent with all regions at once, not the first unsure one.
    assert monotone_stop(torch.tensor([0.01, 0.3, 0.2, 0.9, 0.95])) == 3
    assert monotone_stop(torch.tensor([0.01, 0.02, 0.03])) == 3  # nothing looks like padding
    assert monotone_stop(torch.tensor([0.4, 0.99, 0.99])) == 1  # at least one region always stays


def test_map_stop_fills_content_regions_then_pads_the_rest():
    from smolncm.generator.generate import map_stop_picks

    pad = 3
    logits = torch.full((4, 6), -10.0)
    logits[0, 1] = 5.0  # content
    logits[1, pad], logits[1, 2] = 1.0, 0.0  # leans "pad" (p 0.73) between content regions
    logits[2, 4] = 5.0  # content
    logits[3, pad] = 5.0  # padding
    picks = map_stop_picks(logits, pad, per_region=1, temperature=0.0, rng=None)
    # One cut after region 3: region 2 keeps content (its best non-pad code), region 4 is padding.
    assert picks.tolist() == [1, 2, 4, pad]


def test_more_only_counts_in_the_last_position(tiny_generator_config, tokenizer):
    config = tiny_generator_config
    model = ScriptedModel(config, level0_regions=3, sketches=[[config.more_id, config.more_id, 4]])
    result = generate(model, tokenizer, [3], GREEDY)
    assert (result.more_fired, result.regions) == (0, 3)


def test_more_is_ignored_once_growth_is_used_up(tiny_generator_config, tokenizer):
    from dataclasses import replace

    config = tiny_generator_config
    model = ScriptedModel(config, level0_regions=3, sketches=[[3, 4, config.more_id]])
    result = generate(model, tokenizer, [3], replace(GREEDY, max_more=0))
    assert (result.more_fired, result.regions) == (0, 3)


def test_generation_runs_end_to_end_with_a_real_model(tiny_generator_config, tokenizer):
    torch.manual_seed(0)
    model = NCMGenerator(tiny_generator_config).eval()
    result = generate(model, tokenizer, [3, 4, 5], GenerationSettings(seed=0, max_more=0))
    assert 1 <= result.regions <= result.level0_regions <= tiny_generator_config.max_regions
    assert result.generator_passes == 1 + 1 + (tiny_generator_config.num_levels - 1)
    assert all(0 < t < tiny_generator_config.vocab_size for t in result.tokens)


def test_a_deeper_schedule_gets_rates_and_temperatures_for_every_level(tiny_config):
    from dataclasses import replace as dc_replace

    from smolncm.generator import GeneratorConfig
    from smolncm.generator.config import default_corruption
    from smolncm.generator.generate import default_temperatures

    assert default_corruption(4) == (0.65, 0.5, 0.35)
    assert default_temperatures(4) == (1.0, 0.8, 0.5, 0.0)
    deep = dc_replace(tiny_config, schedule=(1, 2, 4, 8, 8, 8), codebook_sizes=(32,) * 6)
    config = GeneratorConfig.for_tokenizer(deep, dim=32, layers=2, heads=4, kv_heads=2, ffn_dim=64)
    assert config.corruption == (0.65, 0.575, 0.5, 0.425, 0.35)
    assert default_temperatures(6) == (1.0, 0.8, 0.5, 0.0, 0.0, 0.0)

    torch.manual_seed(0)
    tok = NCMTokenizer(deep).eval()
    tok.init_codebooks(padded_answers(deep, batch=16, regions=4, seed=0))
    model = NCMGenerator(config)
    batch = make_batch(config, true_regions=[2, 3], canvas_regions=[2, 3], prompt_lens=[3, 2])
    output, inputs = teacher_forward(model, tok, batch, generator=torch.Generator().manual_seed(0))
    assert len(output.level_logits) == 6
    assert torch.isfinite(generator_loss(output, inputs).total)
    result = generate(model.eval(), tok, [3, 4, 5], GenerationSettings(seed=0, max_more=0))
    assert result.generator_passes == 1 + 1 + 5


def test_percentile_picks_the_first_region_count_reaching_it():
    probs = torch.tensor([0.1, 0.2, 0.4, 0.3])
    assert percentile_regions(probs, 0.5) == 3
    assert percentile_regions(probs, 0.75) == 4
    assert percentile_regions(probs, 1.0) == 4


def test_cached_question_gives_the_same_outputs(tiny_generator_config):
    torch.manual_seed(0)
    model = NCMGenerator(tiny_generator_config).eval()
    prompt, prompt_len = torch.randint(1, 32, (2, 6)), torch.tensor([6, 3])
    blocks = [LevelBlock(b.level, b.canvas.expand(2, -1, -1), b.valid.expand(2, -1))
              for b in random_blocks(tiny_generator_config, regions=2, seed=1)]
    cache = model.encode_prompt(prompt, prompt_len)
    for subset, with_level0 in (([], True), (blocks[:1], False), (blocks[2:3], False), (blocks, True)):
        full = model(prompt, prompt_len, subset, with_level0)
        cached = model(None, None, subset, with_level0, cache=cache)
        if with_level0:
            assert torch.allclose(full.level0_logits, cached.level0_logits, atol=1e-5)
        for a, b in zip(full.level_logits, cached.level_logits):
            assert torch.allclose(a, b, atol=1e-5)


def test_flex_attention_matches_the_dense_mask(tiny_generator_config):
    torch.manual_seed(0)
    model = NCMGenerator(tiny_generator_config).eval()
    prompt, prompt_len = torch.randint(1, 32, (2, 5)), torch.tensor([5, 2])
    blocks = random_blocks(tiny_generator_config, regions=3, seed=2)
    blocks = [LevelBlock(b.level, b.canvas.expand(2, -1, -1), b.valid.expand(2, -1).clone()) for b in blocks]
    blocks[3].valid[1, 8:] = False  # some trimmed positions, as after BLANK
    with torch.no_grad():  # FlexAttention has no backward on CPU; training uses it on GPU only
        dense = model(prompt, prompt_len, blocks, with_level0=True, attention="sdpa")
        flex = model(prompt, prompt_len, blocks, with_level0=True, attention="flex")
    assert torch.allclose(dense.level0_logits, flex.level0_logits, atol=1e-4)
    for level, (a, b) in enumerate(zip(dense.level_logits, flex.level_logits)):
        valid = blocks[level].valid
        assert torch.allclose(a[valid], b[valid], atol=1e-4), f"level {level + 1}"


def test_cached_and_uncached_generation_agree(tiny_generator_config, tokenizer):
    from dataclasses import replace

    torch.manual_seed(0)
    model = NCMGenerator(tiny_generator_config).eval()
    settings = GenerationSettings(seed=3, max_more=0)
    cached = generate(model, tokenizer, [3, 4, 5], settings)
    uncached = generate(model, tokenizer, [3, 4, 5], replace(settings, use_cache=False))
    assert cached == uncached


def test_loss_weighting_by_code_counts_every_code_once(tiny_generator_config, tokenizer):
    torch.manual_seed(0)
    model = NCMGenerator(tiny_generator_config).eval()
    batch = make_batch(tiny_generator_config, [2, 3], [2, 3], [3, 2], labeled=False)
    output, inputs = teacher_forward(model, tokenizer, batch, corrupt=False)
    by_level = generator_loss(output, inputs, weighting="level")
    by_code = generator_loss(output, inputs, weighting="code")
    counts = [int((labels != IGNORE).sum()) for labels in inputs.labels]
    expected = sum(float(loss) * n for loss, n in zip(by_level.levels, counts)) / sum(counts)
    assert abs(float(by_code.total) - expected) < 1e-5
    assert abs(float(by_level.total) - sum(float(x) for x in by_level.levels) / 4) < 1e-5


def test_slot_sticker_separates_positions_that_share_a_parent_code(tiny_generator_config):
    from dataclasses import replace

    def spread(config):
        torch.manual_seed(0)
        model = NCMGenerator(config).eval()
        # Level 3 has 4 positions per region; give all of them the same canvas vector, as
        # copy-expansion does under one parent code, and no question to measure distance from.
        canvas = torch.randn(1, 1, config.canvas_dim).expand(1, 4, -1)
        valid = torch.ones(1, 4, dtype=torch.bool)
        with torch.no_grad():
            piece = model._answer_inputs([LevelBlock(2, canvas, valid)], False, 1)[0]
        return float((piece[0, 0] - piece[0, 1]).abs().max())

    assert spread(tiny_generator_config) == 0.0
    assert spread(replace(tiny_generator_config, slot_sticker=True)) > 0.0


def test_region_sticker_separates_regions_without_a_start_token(tiny_generator_config):
    from dataclasses import replace

    torch.manual_seed(0)
    model = NCMGenerator(replace(tiny_generator_config, region_sticker=True)).eval()
    empty_canvas = LevelBlock(0, torch.zeros(1, 3, tiny_generator_config.canvas_dim), torch.ones(1, 3, dtype=torch.bool))
    level1 = model(torch.zeros(1, 0, dtype=torch.long), torch.tensor([0]), [empty_canvas], with_level0=False).level_logits[0][0]
    assert (level1 - level1[0]).abs().max() > 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (run with .venv-gpu)")
def test_flex_training_step_on_gpu_matches_dense(tiny_generator_config, tokenizer):
    from dataclasses import replace

    torch.manual_seed(0)
    # Compiled FlexAttention needs heads at least 16 wide (the real model's are 64).
    model = NCMGenerator(replace(tiny_generator_config, dim=64)).cuda().train()
    tokenizer = tokenizer.cuda()
    batch = make_batch(tiny_generator_config, [2, 3, 1], [2, 4, 1], [3, 0, 5])
    batch = GeneratorBatch(*(t.cuda() for t in (batch.prompt, batch.prompt_len, batch.answer, batch.true_regions,
                                                  batch.canvas_regions, batch.length_labeled)))
    losses, grads = {}, {}
    for attention in ("sdpa", "flex"):
        model.zero_grad()
        loss = generator_loss(*teacher_forward(model, tokenizer, batch, corrupt=False, attention=attention)).total
        loss.backward()
        losses[attention] = float(loss)
        grads[attention] = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    assert abs(losses["sdpa"] - losses["flex"]) < 1e-3
    assert torch.allclose(grads["sdpa"], grads["flex"], atol=1e-3)


def test_training_canvases_match_the_canvases_generation_builds(tiny_config, tiny_generator_config):
    # With the level filter on, generation rebuilds the canvas through the filter. Training has to
    # feed the same canvas, or the generator meets inputs at inference it never saw.
    from dataclasses import replace

    from smolncm.tokenizer.multiscale import shrink

    tok = NCMTokenizer(replace(tiny_config, level_filter=True)).eval()
    tok.init_codebooks(padded_answers(tok.config, batch=16, regions=4, seed=0))
    config = tiny_generator_config
    batch = make_batch(config, true_regions=[3], canvas_regions=[3], prompt_lens=[2])
    inputs = build_teacher_inputs(batch, tok, config, corrupt=False)
    ids = tok.encode(batch.answer)
    for level in range(1, config.num_levels):
        expected = shrink(tok.quantizer.canvas_from_ids(ids[:level]), config.group_sizes[level])
        assert torch.allclose(inputs.canvases[level], expected, atol=1e-5)


def test_generator_follows_an_interpolating_tokenizer(tiny_config):
    # Schedule entries that do not divide the region: training canvases must still match
    # generation's, positions must sit mid-span, and generation must run end to end.
    from dataclasses import replace

    tok_config = replace(tiny_config, schedule=(1, 2, 3, 4, 6, 8), codebook_sizes=(32,) * 6, interpolate=True,
                         level_filter=True)
    tok = NCMTokenizer(tok_config).eval()
    tok.init_codebooks(padded_answers(tok_config, batch=16, regions=4, seed=0))
    from smolncm.generator import GeneratorConfig

    config = GeneratorConfig.for_tokenizer(tok_config, dim=32, layers=2, heads=4, kv_heads=2, ffn_dim=64)
    batch = make_batch(config, true_regions=[3], canvas_regions=[3], prompt_lens=[2])
    inputs = build_teacher_inputs(batch, tok, config, corrupt=False)
    ids = tok.encode(batch.answer)
    for level in range(1, config.num_levels):
        expected = tok.quantizer.down(level, tok.quantizer.canvas_from_ids(ids[:level]))
        assert inputs.canvases[level].shape[1] == 3 * config.schedule[level]
        assert torch.allclose(inputs.canvases[level], expected, atol=1e-5)
    layout = build_layout(torch.tensor([0]), 0, False, [(8 / 3, torch.ones(1, 3))])
    assert torch.allclose(layout.positions[0], torch.tensor([5 / 6, 3.5, 37 / 6]))
    result = generate(NCMGenerator(config).eval(), tok, [1, 2, 3], GenerationSettings(seed=0))
    assert result.generator_passes == 1 + 1 + (config.num_levels - 1)


def test_corrective_targets_repair_the_damaged_canvas(tiny_generator_config, tokenizer):
    # Default targets are the true codes even when the input canvas was corrupted, so later levels
    # cannot undo an earlier mistake. Corrective targets re-encode what is still missing from the
    # canvas the generator was actually given.
    from dataclasses import replace

    import torch.nn.functional as F

    plain = replace(tiny_generator_config, corruption=(1.0, 1.0, 1.0))
    fixing = replace(plain, corrective_targets=True)
    batch = make_batch(plain, true_regions=[3, 3], canvas_regions=[3, 3], prompt_lens=[2, 2])
    clean = build_teacher_inputs(batch, tokenizer, fixing, corrupt=False)
    true = build_teacher_inputs(batch, tokenizer, plain, corrupt=False)
    assert all(torch.equal(a, b) for a, b in zip(clean.labels, true.labels))  # nothing to repair

    seed = lambda: torch.Generator().manual_seed(0)
    damaged_true = build_teacher_inputs(batch, tokenizer, plain, corrupt=True, generator=seed())
    damaged_fix = build_teacher_inputs(batch, tokenizer, fixing, corrupt=True, generator=seed())
    assert torch.equal(damaged_true.labels[0], damaged_fix.labels[0])
    assert not torch.equal(damaged_true.labels[-1], damaged_fix.labels[-1])
    z, q, last = tokenizer.embed(batch.answer), tokenizer.quantizer, plain.num_levels - 1

    def miss(inputs):  # distance from z once the last level's target is added to its input canvas
        return float((z - inputs.canvases[last] - q.shape(last, q.up(last, F.embedding(inputs.labels[last], q.codebook(last))))).pow(2).mean())

    assert miss(damaged_fix) < miss(damaged_true)


def _two_step_setup(tiny_config):
    from dataclasses import replace

    from smolncm.generator import GeneratorConfig

    tok_config = replace(tiny_config, schedule=(1, 2, 4, 8, 8), codebook_sizes=(32,) * 5, level_filter=True)
    tok = NCMTokenizer(tok_config).eval()
    tok.init_codebooks(padded_answers(tok_config, batch=16, regions=4, seed=0))
    plain = GeneratorConfig.for_tokenizer(tok_config, dim=32, layers=2, heads=4, kv_heads=2, ffn_dim=64)
    return tok, plain, replace(plain, two_step=True)


def test_two_step_levels_choose_half_then_the_other_half(tiny_config):
    # Full-resolution levels get two blocks: the first is graded on every other position, the
    # second sees those codes on its canvas and is graded on the rest.
    tok, plain, config = _two_step_setup(tiny_config)
    assert config.two_step_levels == (3, 4)
    batch = make_batch(config, true_regions=[3], canvas_regions=[3], prompt_lens=[2])
    one = build_teacher_inputs(batch, tok, plain, corrupt=False)
    two = build_teacher_inputs(batch, tok, config, corrupt=False)
    assert two.block_levels == (0, 1, 2, 3, 3, 4, 4)
    assert [c is not None for c in two.chosen] == [False, False, False, False, True, False, True]
    for level, (first, second) in ((3, (3, 4)), (4, (5, 6))):
        even = torch.arange(one.labels[level].shape[1]) % 2 == 0
        assert torch.equal(two.chosen[second], even)
        assert (two.labels[first][:, ~even] == IGNORE).all() and (two.labels[second][:, even] == IGNORE).all()
        merged = torch.where(even, two.labels[first], two.labels[second])
        assert torch.equal(merged, one.labels[level])
        assert torch.equal(two.canvases[first], one.canvases[level])
        assert not torch.allclose(two.canvases[second], two.canvases[first])
    # The second block of the last level sees exactly what generation would build from the picks.
    from smolncm.generator.teacher import half_chosen_canvas

    ids = tok.encode(batch.answer)
    expected = half_chosen_canvas(tok, 4, tok.quantizer.canvas_from_ids(ids[:4]), ids[4])
    assert torch.allclose(two.canvases[6], expected, atol=1e-5)


def test_two_step_random_trains_on_a_random_half_per_example(tiny_config):
    from dataclasses import replace

    tok, plain, config = _two_step_setup(tiny_config)
    config = replace(config, two_step_random=True)
    batch = make_batch(config, true_regions=[3, 3], canvas_regions=[3, 3], prompt_lens=[2, 2])
    one = build_teacher_inputs(batch, tok, plain, corrupt=False)
    two = build_teacher_inputs(batch, tok, config, corrupt=True, generator=torch.Generator().manual_seed(0))
    first, second = 5, 6  # the last level's two blocks
    chosen = two.chosen[second]
    assert chosen.shape == one.labels[4].shape and 0 < chosen.float().mean() < 1
    assert not torch.equal(chosen[0], chosen[1]), "each example draws its own half"
    assert (two.labels[first][~chosen] == IGNORE).all() and (two.labels[second][chosen] == IGNORE).all()
    assert torch.equal(torch.where(chosen, two.labels[first], two.labels[second]), one.labels[4])


def test_mean_field_first_half_takes_half_of_each_region_and_splits_lookalikes():
    from smolncm.generator.generate import mean_field_first

    # One region of 4 positions: 0 and 1 lean the same way (margin 0.6), 2 and 3 lean different
    # ways (margin 0.5). Confidence alone (no rounds) picks the look-alikes together; the coupling
    # (at most 1 in logit units, so it only matters for unsure positions) pulls them apart.
    logits = torch.full((4, 6), -5.0)
    logits[0, 1] = logits[1, 1] = 1.0
    logits[0, 0] = logits[1, 0] = 0.4
    logits[2, 2], logits[2, 3] = 1.0, 0.5
    logits[3, 4], logits[3, 5] = 1.0, 0.5
    assert mean_field_first(logits, per_region=4, rounds=0).tolist() == [True, True, False, False]
    first = mean_field_first(logits, per_region=4, rounds=2)
    assert first.sum() == 2
    assert not (first[0] and first[1]), "two positions about to pick the same code are not both chosen first"
    two_regions = mean_field_first(torch.cat([logits, logits]), per_region=4, rounds=2)
    assert two_regions[:4].sum() == 2 and two_regions[4:].sum() == 2


def test_two_step_generation_adds_one_pass_per_full_resolution_level(tiny_config):
    tok, plain, config = _two_step_setup(tiny_config)
    torch.manual_seed(0)
    settings = GenerationSettings(seed=0, max_more=0, regions_override=2)
    base = generate(NCMGenerator(plain).eval(), tok, [3, 4, 5], settings)
    model = NCMGenerator(config).eval()
    out = generate(model, tok, [3, 4, 5], settings)
    assert out.generator_passes == base.generator_passes + 2
    # The sticker tells the second pass which positions are already decided, so it must matter.
    blocks = random_blocks(config, regions=2, seed=1)
    last = blocks[-1]
    chosen = torch.arange(last.canvas.shape[1]) % 2 == 0
    a = model(torch.tensor([[3, 4]]), torch.tensor([2]), [last], False).level_logits[0]
    b = model(torch.tensor([[3, 4]]), torch.tensor([2]), [LevelBlock(last.level, last.canvas, last.valid, chosen)], False).level_logits[0]
    assert not torch.allclose(a, b)


def test_two_step_span_moves_the_two_pass_levels(tiny_config):
    # The span names the levels chosen in two passes, full resolution or not; the levels after
    # it go back to one pass.
    from dataclasses import replace

    from smolncm.generator.teacher import half_chosen_canvas

    tok, plain, config = _two_step_setup(tiny_config)
    config = replace(config, two_step_span=(2, 3))
    assert config.two_step_levels == (2, 3)
    batch = make_batch(config, true_regions=[3], canvas_regions=[3], prompt_lens=[2])
    one = build_teacher_inputs(batch, tok, plain, corrupt=False)
    two = build_teacher_inputs(batch, tok, config, corrupt=False)
    assert two.block_levels == (0, 1, 2, 2, 3, 3, 4)
    assert [c is not None for c in two.chosen] == [False, False, False, True, False, True, False]
    even = torch.arange(one.labels[2].shape[1]) % 2 == 0  # the 4-position level
    assert torch.equal(torch.where(even, two.labels[2], two.labels[3]), one.labels[2])
    assert (two.labels[2][:, ~even] == IGNORE).all() and (two.labels[3][:, even] == IGNORE).all()
    assert torch.equal(two.labels[6], one.labels[4]), "the level after the span is one pass again"
    ids = tok.encode(batch.answer)
    expected = half_chosen_canvas(tok, 2, tok.quantizer.canvas_from_ids(ids[:2]), ids[2])
    assert torch.allclose(two.canvases[3], expected, atol=1e-5)
    settings = GenerationSettings(seed=0, max_more=0, regions_override=2)
    base = generate(NCMGenerator(plain).eval(), tok, [3, 4, 5], settings)
    assert generate(NCMGenerator(config).eval(), tok, [3, 4, 5], settings).generator_passes == base.generator_passes + 2
    for bad in ((0, 2), (3, 2), (2, 5)):
        with pytest.raises(ValueError):
            replace(config, two_step_span=bad)
    with pytest.raises(ValueError):
        replace(plain, two_step_span=(2, 3))


def test_confidence_first_half_keeps_each_regions_surest_picks():
    from smolncm.generator.generate import confidence_first

    # Two regions of 4 positions. Confidence is the probability of the code that was picked, so a
    # position that picked an unlikely code is not kept even when its top option is very likely.
    logits = torch.zeros(8, 5)
    for position, margin in enumerate((3.0, 0.5, 2.0, 1.0, 0.2, 4.0, 0.1, 1.5)):
        logits[position, 0] = margin
    picked = torch.zeros(8, dtype=torch.long)
    assert confidence_first(logits, picked, per_region=4).tolist() == [True, False, True, False, False, True, False, True]
    picked[0] = 1  # the surest position sampled an unlikely code
    assert confidence_first(logits, picked, per_region=4).tolist() == [False, False, True, True, False, True, False, True]


def test_a_one_step_checkpoint_can_start_a_two_step_model(tiny_config, tmp_path):
    from dataclasses import asdict

    from smolncm.generator.train import load_generator

    tok, plain, config = _two_step_setup(tiny_config)
    model = NCMGenerator(plain)
    path = tmp_path / "generator.pt"
    torch.save({"config": asdict(plain), "model": model.state_dict()}, path)
    grown = load_generator(path, "cpu", overrides={"two_step": True})
    assert grown.config.two_step and grown.step_stickers is not None
    assert torch.equal(grown.level_heads[0].weight, model.level_heads[0].weight)


def test_guidance_mixes_with_and_without_the_question():
    from smolncm.generator.generate import guided

    with_q, without_q = torch.tensor([[2.0, 0.0, 0.0]]), torch.tensor([[0.0, 2.0, 0.0]])
    assert torch.allclose(guided(with_q, without_q, 1.0), with_q.log_softmax(-1))
    assert torch.allclose(guided(with_q, without_q, 0.0), without_q.log_softmax(-1))
    pushed = guided(with_q, without_q, 3.0)
    # Past 1.0 the option the question favours gains and the one it disfavours loses.
    assert pushed[0, 0] - pushed[0, 1] > (with_q.log_softmax(-1)[0, 0] - with_q.log_softmax(-1)[0, 1])


def test_guidance_and_candidates_are_off_by_default_and_cost_what_they_should(tiny_generator_config, tokenizer):
    torch.manual_seed(0)
    model = NCMGenerator(tiny_generator_config).eval()
    base = GenerationSettings(seed=0, max_more=0, regions_override=2)
    plain = generate(model, tokenizer, [3, 4, 5], base)
    from dataclasses import replace

    same = generate(model, tokenizer, [3, 4, 5], replace(base, guidance=1.0, candidates=1))
    assert same.tokens == plain.tokens and same.generator_passes == plain.generator_passes
    guided_run = generate(model, tokenizer, [3, 4, 5], replace(base, guidance=2.0))
    assert guided_run.generator_passes == 2 * plain.generator_passes  # every level pass runs twice
    many = generate(model, tokenizer, [3, 4, 5], replace(base, candidates=3))
    assert many.generator_passes == 3 * plain.generator_passes


def test_the_most_agreed_candidate_is_kept():
    from smolncm.generator.generate import most_agreed

    assert most_agreed([[1, 2, 3, 4], [9, 9, 9], [1, 2, 3, 5], [1, 2, 7, 4]]) == 0
    assert most_agreed([[5, 6]]) == 0


def _interpolating_setup(tiny_config):
    from dataclasses import replace

    from smolncm.generator import GeneratorConfig

    tok_config = replace(tiny_config, schedule=(1, 2, 3, 4, 6, 8), codebook_sizes=(32,) * 6, interpolate=True,
                         level_filter=True)
    tok = NCMTokenizer(tok_config).eval()
    tok.init_codebooks(padded_answers(tok_config, batch=16, regions=4, seed=0))
    config = GeneratorConfig.for_tokenizer(tok_config, dim=32, layers=2, heads=4, kv_heads=2, ffn_dim=64)
    torch.manual_seed(0)
    return tok, config, NCMGenerator(config).eval()


def test_soft_decisions_and_penalties_are_off_by_default():
    settings = GenerationSettings()
    assert not settings.soft_decisions
    assert settings.frequency_penalty == 0.0 and settings.frequency_deficit == 0.0
    assert settings.adjacency_penalty == () and settings.frequency_allowance is None


def test_soft_decisions_at_a_tiny_soft_temperature_match_hard_decisions(tiny_config):
    # Through interpolation and the level filter: the mixture collapses onto the argmax code,
    # so every canvas and the decoded words must come out as with hard picks.
    from dataclasses import replace

    tok, config, model = _interpolating_setup(tiny_config)
    for prompt in ([3, 4, 5], [7], [1, 2, 3, 4, 5, 6]):
        hard = GenerationSettings(seed=0, temperatures=(0.0,) * config.num_levels)
        a = generate(model, tok, prompt, hard)
        b = generate(model, tok, prompt, replace(hard, soft_decisions=True, soft_temperature=1e-6))
        assert (a.tokens, a.regions, a.generator_passes) == (b.tokens, b.regions, b.generator_passes)


def test_a_mixture_of_codes_builds_the_mixture_of_their_canvases(tiny_config):
    # Expanding is linear and the level filter affine, so a soft code's canvas is exactly the
    # probability-weighted canvas of the entries it mixes, as in the reference.
    tok, config, _ = _interpolating_setup(tiny_config)
    q, generator = tok.quantizer, torch.Generator().manual_seed(0)
    a = [torch.randint(0, 32, (1, 2 * per), generator=generator) for per in config.schedule]
    b = [torch.randint(0, 32, (1, 2 * per), generator=generator) for per in config.schedule]
    codes = lambda ids: [q.codebook(level)[i] for level, i in enumerate(ids)]  # noqa: E731
    assert torch.equal(q.canvas_from_codes(codes(a)), q.canvas_from_ids(a))
    mixed = [0.3 * x + 0.7 * y for x, y in zip(codes(a), codes(b))]
    assert torch.allclose(q.canvas_from_codes(mixed), 0.3 * q.canvas_from_ids(a) + 0.7 * q.canvas_from_ids(b), atol=1e-5)


def test_soft_decisions_keep_blank_and_more_working(tiny_generator_config, tokenizer):
    from dataclasses import replace

    config = tiny_generator_config
    soft = replace(GREEDY, soft_decisions=True)
    model = ScriptedModel(config, level0_regions=2, sketches=[[5, config.more_id], [5, 6, config.blank_id, 7]])
    result = generate(model, tokenizer, [3, 4, 5], soft)
    assert (result.level0_regions, result.more_fired, result.regions) == (2, 1, 2)
    with pytest.raises(ValueError):
        generate(model, tokenizer, [3], replace(soft, soft_temperature=0.0))


def test_soft_level_code_is_the_probability_weighted_codebook_average():
    from smolncm.generator.generate import soft_codes

    codebook = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    logits = torch.tensor([[0.0, 0.0, 50.0, 50.0]])  # two extra options past the codebook (BLANK, MORE)
    assert torch.allclose(soft_codes(logits, codebook, 1.0), torch.tensor([[0.5, 0.5]]))
    sharp = soft_codes(torch.tensor([[0.0, 1.0]]), codebook, 0.5)
    assert torch.allclose(sharp, (torch.tensor([0.0, 2.0]).softmax(-1) @ codebook)[None])


def test_penalized_picking_follows_the_reference_rule():
    from smolncm.generator.generate import penalized_argmax

    logits = torch.tensor([[3.0, 2.0, 0.0]]).repeat(4, 1)
    off = penalized_argmax(logits, 0.0, 0.0, (), None, stop_id=None)
    assert torch.equal(off, logits.argmax(-1))
    # Each earlier use of a token costs `frequency` per use: token 0 wins, then loses to token 1 (3 - 1.5 < 2), ...
    assert penalized_argmax(logits, 1.5, 0.0, (), None, stop_id=None).tolist() == [0, 1, 0, 1]
    # An allowance (expected share x length) is free; only uses past it are penalized.
    allowance = torch.tensor([0.5, 0.25, 0.25])
    assert penalized_argmax(logits, 1.5, 0.0, (), allowance, stop_id=None).tolist() == [0, 0, 0, 1]
    # The deficit pulls up tokens still under their allowance, more strongly early on.
    assert penalized_argmax(logits, 1.5, 4.0, (), torch.tensor([0.0, 0.0, 1.0]), stop_id=None)[0] == 2
    # Adjacency: the last `window` tokens cost strength x decay^distance, newest first.
    assert penalized_argmax(logits, 0.0, 0.0, (1.5,), None, stop_id=None).tolist() == [0, 1, 0, 1]
    close = torch.tensor([[3.0, 2.6, 2.4]]).repeat(4, 1)
    assert penalized_argmax(close, 0.0, 0.0, (2.0, 1), None, stop_id=None).tolist() == [0, 1, 0, 1]
    assert penalized_argmax(close, 0.0, 0.0, (2.0, 2, 0.5), None, stop_id=None).tolist() == [0, 1, 2, 0]
    # Positions after the stop token are never used, so picking stops there.
    stopping = penalized_argmax(torch.tensor([[0.0, 1.0, 0.0], [5.0, 0.0, 0.0], [0.0, 0.0, 9.0]]), 1.0, 0.0, (), None, stop_id=0)
    assert stopping.tolist()[:2] == [1, 0]
    # The stop token keeps the model's own score: a large allowance share (PAD fills most training
    # canvases) must not let the deficit end the answer at its first position.
    padded = torch.tensor([[0.0, 3.0, 2.0]]).repeat(4, 1)
    assert penalized_argmax(padded, 1.0, 1.0, (), torch.tensor([0.9, 0.05, 0.05]), stop_id=0)[0] == 1


def test_frequency_penalty_cuts_repeats_in_generated_answers(tiny_config):
    from dataclasses import replace

    tok, config, model = _interpolating_setup(tiny_config)
    plain = GenerationSettings(seed=0, regions_override=4, max_more=0, temperatures=(0.0,) * config.num_levels)

    def repeats(tokens):
        return len(tokens) - len(set(tokens))

    a = generate(model, tok, [3, 4, 5], plain)
    b = generate(model, tok, [3, 4, 5], replace(plain, frequency_penalty=50.0))
    assert repeats(a.tokens) > 0 and repeats(b.tokens) < repeats(a.tokens)


def test_end_features_hold_one_row_per_kept_region(tiny_generator_config, tokenizer):
    from dataclasses import replace

    torch.manual_seed(0)
    model = NCMGenerator(tiny_generator_config).eval()
    settings = GenerationSettings(seed=0, max_more=0, regions_override=3, keep_end_features=True)
    result = generate(model, tokenizer, [3, 4, 5], settings)
    kept = result.end_features.shape[0]
    assert result.end_features.shape[1] == tiny_generator_config.dim
    assert result.regions <= kept <= 3, "features cover the regions BLANK kept; padding may end the text sooner"
    assert generate(model, tokenizer, [3, 4, 5], replace(settings, keep_end_features=False)).end_features is None


def test_end_detector_cuts_the_answer_after_the_region_it_picks(tiny_generator_config, tokenizer):
    from smolncm.generator.end_detector import EndDetector

    torch.manual_seed(0)
    model = NCMGenerator(tiny_generator_config).eval()
    detector = EndDetector(tiny_generator_config.dim)
    with torch.no_grad():
        for p in detector.parameters():
            p.zero_()
        detector.out.bias.fill_(0.0)
    detector.region_bias.data = torch.tensor([0.0, 5.0, 0.0, 0.0])  # always the second region
    settings = GenerationSettings(seed=0, max_more=0, regions_override=3)
    plain = generate(model, tokenizer, [3, 4, 5], settings)
    from dataclasses import replace

    cut = generate(model, tokenizer, [3, 4, 5], replace(settings, end_detector=detector))
    assert cut.tokens == plain.tokens[: 2 * tiny_generator_config.region_size]
    assert cut.regions == min(plain.regions, 2) and cut.generator_passes == plain.generator_passes


def test_end_detector_learns_where_answers_end():
    from smolncm.generator.end_detector import end_accuracy, train_end_detector

    gen = torch.Generator().manual_seed(0)
    marker = torch.randn(16, generator=gen)
    features, targets = [], []
    for i in range(400):
        regions = 2 + i % 5
        f = torch.randn(regions, 16, generator=gen)
        end = i % regions
        f[end] += 3 * marker  # the region the answer ends in looks different
        features.append(f)
        targets.append(end)
    detector = train_end_detector(features[:300], targets[:300], dim=16, steps=300, seed=0)
    assert end_accuracy(detector, features[300:], targets[300:]) > 0.9


def _trim_config(tiny_generator_config, **extra):
    from dataclasses import replace

    return replace(tiny_generator_config, trim_level=2, **extra)


def test_spare_regions_get_another_answers_codes(tiny_generator_config, tokenizer):
    from smolncm.generator.teacher import spare_codes

    config = _trim_config(tiny_generator_config)
    batch = make_batch(config, true_regions=[2, 2, 3], canvas_regions=[2, 4, 2], prompt_lens=[4, 2, 3])
    codes = list(tokenizer.encode(batch.answer))
    filled = spare_codes(codes, batch, config)
    assert len(filled) == config.trim_level
    for level in range(config.trim_level):
        per = config.schedule[level]
        # Row 1's spare regions 2 and 3 take the next row over's (row 0's) regions 0 and 1.
        assert filled[level][1, 2 * per :].tolist() == codes[level][0, : 2 * per].tolist()
        assert filled[level][1, : 2 * per].tolist() == codes[level][1, : 2 * per].tolist()
        for row in (0, 2):  # exact and too small: nothing changes
            assert torch.equal(filled[level][row], codes[level][row])


def test_trim_level_sees_spare_regions_and_learns_to_cut_them(tiny_generator_config, tokenizer):
    config = _trim_config(tiny_generator_config)
    batch = make_batch(config, true_regions=[2, 2, 3], canvas_regions=[2, 4, 2], prompt_lens=[4, 2, 3])
    inputs = build_teacher_inputs(batch, tokenizer, config, corrupt=False)
    codes = tokenizer.encode(batch.answer)
    assert inputs.labels[0][1, 2:].tolist() == [config.blank_id] * 2, "level 1 still trims"
    for level in (1, 2):
        per = config.schedule[level]
        valid, labels = inputs.valid[level], inputs.labels[level]
        assert valid[1].all(), "spare regions reach the trim level"
        assert labels[1, : 2 * per].tolist() == codes[level][1, : 2 * per].tolist()
    assert (inputs.labels[1][1, 2 * 2 :] == IGNORE).all(), "filler is not graded before the trim level"
    per = config.schedule[2]
    trim = inputs.labels[2][1]
    assert trim[2 * per] == config.trim_blank_id and trim[3 * per] == config.trim_blank_id
    assert (trim[2 * per + 1 : 3 * per] == IGNORE).all() and (trim[3 * per + 1 :] == IGNORE).all()
    assert config.trim_blank_id not in inputs.labels[2][0] and config.trim_blank_id not in inputs.labels[2][2]
    later = config.schedule[3]
    assert inputs.valid[3][1, : 2 * later].all() and not inputs.valid[3][1, 2 * later :].any(), "cut regions end there"
    assert not inputs.valid[2][2].any(), "MORE rows still skip the fine levels"


class TrimScriptedModel(ScriptedModel):
    """Also fires the trim level's BLANK everywhere, so only the allowed spots can count."""

    def __init__(self, config, level0_regions, sketches):
        super().__init__(config, level0_regions, sketches)
        self.seen = []

    def __call__(self, prompt, prompt_len, blocks, with_level0, cache=None, attention="sdpa"):
        out = super().__call__(prompt, prompt_len, blocks, with_level0, cache, attention)
        if with_level0:
            return out
        level = blocks[0].level
        self.seen.append((level, blocks[0].canvas.shape[1]))
        if level != self.config.trim_level:
            return out
        logits = out.level_logits[0].clone()
        logits[0, :, self.config.trim_blank_id] = 10.0
        return GeneratorOutput(None, (logits,))


def test_generation_cuts_at_the_first_region_the_trim_level_blanks(tiny_generator_config, tokenizer):
    from dataclasses import replace

    config = _trim_config(tiny_generator_config)
    model = TrimScriptedModel(config, level0_regions=3, sketches=[[5, 6, 7]])
    result = generate(model, tokenizer, [3, 4], GREEDY)
    # BLANK never counts in the first region or off a region's first position: region 1 is cut.
    assert (result.regions, result.late_trimmed) == (1, 2)
    assert model.seen[-1] == (3, 1 * config.schedule[3]), "later levels run on the kept region only"
    assert len(result.tokens) <= config.region_size
    off = TrimScriptedModel(config, level0_regions=3, sketches=[[5, 6, 7]])
    kept = generate(off, tokenizer, [3, 4], replace(GREEDY, second_trim=False))
    assert (kept.regions, kept.late_trimmed) == (3, 0)


def test_tiny_generator_learns_to_cut_filled_spare_regions(tiny_generator_config, tokenizer):
    torch.manual_seed(0)
    config = _trim_config(tiny_generator_config)
    model = NCMGenerator(config).train()
    batch = make_batch(config, [1, 2, 1, 2, 3, 1], [3, 4, 2, 2, 4, 4], [3, 5, 2, 4, 1, 6], seed=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(250):
        loss = generator_loss(*teacher_forward(model, tokenizer, batch, corrupt=False)).total
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    output, inputs = teacher_forward(model, tokenizer, batch, corrupt=False)
    labels = inputs.labels[config.trim_level]
    blank = labels == config.trim_blank_id
    keep = (labels != IGNORE) & ~blank
    predicted = output.level_logits[config.trim_level].argmax(-1)
    assert blank.sum() >= 8 and (predicted[blank] == config.trim_blank_id).float().mean() > 0.9
    assert (predicted[keep] != config.trim_blank_id).float().mean() > 0.9


def test_a_checkpoint_without_the_trim_gets_a_fresh_blank_row(tiny_generator_config, tmp_path):
    from dataclasses import asdict

    from smolncm.generator.train import load_generator

    torch.manual_seed(0)
    plain = NCMGenerator(tiny_generator_config)
    path = tmp_path / "generator.pt"
    torch.save({"config": asdict(tiny_generator_config), "model": plain.state_dict()}, path)
    grown = load_generator(path, "cpu", overrides={"trim_level": 2})
    head = grown.level_heads[2].weight
    assert head.shape[0] == tiny_generator_config.codebook_sizes[2] + 1
    assert torch.equal(head[:-1], plain.level_heads[2].weight)


def test_oracle_levels_start_generation_from_the_true_codes(tiny_generator_config, tokenizer):
    from dataclasses import replace

    config = tiny_generator_config
    torch.manual_seed(0)
    model = NCMGenerator(config).eval()
    answer = padded_answers(tokenizer.config, batch=1, regions=3, seed=5)
    true = tokenizer.encode(answer)
    end = answer[0].tolist().index(config.pad_id) if config.pad_id in answer[0] else answer.shape[1]
    # Every level given: nothing is generated and the tokenizer's own rebuild comes back.
    full = generate(model, tokenizer, [3, 4], replace(GREEDY, oracle_ids=tuple(true)))
    rebuilt = tokenizer.decode(list(true)).argmax(-1)[0].tolist()
    assert full.generator_passes == 0 and full.regions == 3
    assert full.tokens == (rebuilt[: rebuilt.index(config.pad_id)] if config.pad_id in rebuilt else rebuilt)
    # Two levels given: level 0 and levels 1-2 are skipped, the rest are the model's.
    part = generate(model, tokenizer, [3, 4], replace(GREEDY, oracle_ids=tuple(true[:2])))
    assert part.generator_passes == config.num_levels - 2 and part.regions == 3 and part.more_fired == 0
    assert len(part.tokens) <= 3 * config.region_size and end <= 3 * config.region_size


class RecordingModel:
    """Stands in for the generator in rollout training: always picks `code`, and keeps every
    canvas it was shown so a test can tell which canvas the picks were made from."""

    def __init__(self, config, code=7):
        self.config, self.code, self.shown = config, code, {}

    def encode_prompt(self, prompt, prompt_len):
        return "cached question"

    def __call__(self, prompt, prompt_len, blocks, with_level0, cache=None, attention="sdpa"):
        block = blocks[0]
        self.shown[block.level] = block.canvas.clone()
        logits = torch.zeros(*block.canvas.shape[:2], self.config.level_options(block.level))
        logits[..., self.code] = 10.0
        return GeneratorOutput(None, (logits,))


def _rollout_setup(tiny_generator_config, mode, **extra):
    from dataclasses import replace

    # Level 1 is the plan and stays true (rate 0); the fine rates are 1.0 so that any random
    # corruption left at the rollout levels would show.
    config = replace(tiny_generator_config, corruption=(0.0, 1.0, 1.0), rollout=mode, rollout_from=1, **extra)
    batch = make_batch(config, true_regions=[3, 2], canvas_regions=[3, 2], prompt_lens=[2, 3])
    return config, batch


@pytest.mark.parametrize("mode", ["pass", "generate"])
def test_rollout_feeds_the_models_own_picks_to_the_fine_levels(tiny_generator_config, tokenizer, mode):
    import torch.nn.functional as F

    config, batch = _rollout_setup(tiny_generator_config, mode)
    model, q = RecordingModel(config), tokenizer.quantizer
    inputs = build_teacher_inputs(batch, tokenizer, config, corrupt=True, sketch_model=model)
    plain = build_teacher_inputs(batch, tokenizer, tiny_generator_config, corrupt=False)
    assert all(torch.equal(a, b) for a, b in zip(inputs.labels, plain.labels))  # still graded on the true codes
    assert sorted(model.shown) == [1, 2]  # the last level's picks are never fed, so it is not asked

    ids = tokenizer.encode(batch.answer)
    canvas = q.shape(0, q.up(0, F.embedding(ids[0], q.codebook(0))))
    assert torch.allclose(inputs.canvases[1], q.down(1, canvas), atol=1e-6)  # the plan is untouched
    for level in (1, 2):
        picks = torch.where(inputs.valid[level], model.code, ids[level])
        canvas = canvas + q.shape(level, q.up(level, F.embedding(picks, q.codebook(level))))
        assert torch.allclose(inputs.canvases[level + 1], q.down(level + 1, canvas), atol=1e-5)


def test_rollout_modes_differ_in_the_canvas_the_picks_are_made_from(tiny_generator_config, tokenizer):
    shown, canvases = {}, {}
    for mode in ("pass", "generate"):
        config, batch = _rollout_setup(tiny_generator_config, mode)
        model = RecordingModel(config)
        canvases[mode] = build_teacher_inputs(batch, tokenizer, config, corrupt=True, sketch_model=model).canvases
        shown[mode] = model.shown
    true = build_teacher_inputs(batch, tokenizer, tiny_generator_config, corrupt=False).canvases
    # One extra pass: every pick is made from the true canvas. Full generation: from the canvas
    # the model has built so far, which is also what the level then trains on.
    assert torch.allclose(shown["pass"][2], true[2], atol=1e-5)
    assert torch.allclose(shown["generate"][2], canvases["generate"][2], atol=1e-6)
    assert not torch.allclose(shown["generate"][2], true[2], atol=1e-3)
    assert torch.allclose(shown["pass"][1], shown["generate"][1], atol=1e-6)


def test_rollout_repair_grades_levels_on_the_code_that_fixes_their_canvas(tiny_generator_config, tokenizer):
    import torch.nn.functional as F

    config, batch = _rollout_setup(tiny_generator_config, "generate")
    fixing, _ = _rollout_setup(tiny_generator_config, "generate", rollout_repair=True)
    true = build_teacher_inputs(batch, tokenizer, config, corrupt=True, sketch_model=RecordingModel(config))
    fixed = build_teacher_inputs(batch, tokenizer, fixing, corrupt=True, sketch_model=RecordingModel(fixing))
    assert all(torch.allclose(a, b) for a, b in zip(true.canvases, fixed.canvases))
    # Levels whose canvas holds no picks keep the true code; later ones get the repairing code.
    assert torch.equal(true.labels[0], fixed.labels[0]) and torch.equal(true.labels[1], fixed.labels[1])
    assert not torch.equal(true.labels[-1], fixed.labels[-1])
    z, q, last = tokenizer.embed(batch.answer).detach(), tokenizer.quantizer, config.num_levels - 1

    def miss(inputs):  # distance from z once the last level's target is added to its input canvas
        target = inputs.labels[last].clamp(min=0)
        return float((z - inputs.canvases[last] - q.shape(last, q.up(last, F.embedding(target, q.codebook(last))))).pow(2).mean())

    assert miss(fixed) < miss(true)


def test_rollout_is_off_at_evaluation_and_trains_with_a_real_model(tiny_generator_config, tokenizer):
    config, batch = _rollout_setup(tiny_generator_config, "generate", rollout_repair=True)
    plain = build_teacher_inputs(batch, tokenizer, tiny_generator_config, corrupt=False)
    quiet = build_teacher_inputs(batch, tokenizer, config, corrupt=False)
    assert all(torch.equal(a, b) for a, b in zip(plain.canvases, quiet.canvases))
    assert all(torch.equal(a, b) for a, b in zip(plain.labels, quiet.labels))
    torch.manual_seed(0)
    model = NCMGenerator(config)
    output, inputs = teacher_forward(model, tokenizer, batch, corrupt=True)
    loss = generator_loss(output, inputs).total
    loss.backward()
    assert torch.isfinite(loss) and model.level_heads[-1].weight.grad.abs().sum() > 0


def test_rollout_settings_are_checked(tiny_generator_config):
    from dataclasses import replace

    for bad in (dict(rollout="sometimes"), dict(rollout_repair=True), dict(rollout="pass", rollout_from=0),
                dict(rollout="pass", rollout_from=3), dict(rollout="pass", rollout_from=1, corrective_targets=True)):
        with pytest.raises(ValueError):
            replace(tiny_generator_config, **bad)


def test_random_corruption_draws_one_rate_per_example_and_spares_the_first_level(tiny_generator_config, tokenizer):
    from dataclasses import replace

    from smolncm.generator.teacher import _corrupt

    ids = torch.arange(40).reshape(2, 20) % 7
    out = _corrupt(ids, torch.tensor([[0.0], [1.0]]), 1000, torch.Generator().manual_seed(0))
    assert torch.equal(out[0], ids[0]) and (out[1] != ids[1]).float().mean() > 0.9

    config = replace(tiny_generator_config, corruption_random=True)
    batch = make_batch(config, true_regions=[3] * 8, canvas_regions=[3] * 8, prompt_lens=[2] * 8)
    clean = build_teacher_inputs(batch, tokenizer, config, corrupt=False)
    damaged = build_teacher_inputs(batch, tokenizer, config, corrupt=True, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(clean.canvases[1], damaged.canvases[1])  # the first level's codes are never swapped
    moved = (clean.canvases[3] - damaged.canvases[3]).abs().flatten(1).mean(dim=1)
    assert moved.max() > 4 * moved.min() and moved.max() > 0  # some examples nearly clean, some heavily damaged
    assert all(torch.equal(a, b) for a, b in zip(clean.labels, damaged.labels))
    with pytest.raises(ValueError):
        replace(config, rollout="pass", rollout_from=1)


def test_batched_generation_gives_each_row_the_answer_it_gets_alone(tiny_generator_config, tokenizer):
    from dataclasses import replace

    from smolncm.generator.batched import generate_batch

    torch.manual_seed(0)
    model = NCMGenerator(tiny_generator_config).eval()
    with torch.no_grad():
        model.level0_head.weight.mul_(40)  # a random head guesses one size for every question
    rng = torch.Generator().manual_seed(1)
    prompts = [torch.randint(1, 32, (int(n),), generator=rng).tolist() for n in torch.randint(1, 9, (12,), generator=rng)]
    seeds = list(range(100, 112))
    settings = GenerationSettings(percentile=0.7)
    together = generate_batch(model, tokenizer, prompts, settings, seeds)
    alone = [generate(model, tokenizer, p, replace(settings, seed=s)) for p, s in zip(prompts, seeds)]
    assert together == alone
    assert len({g.regions for g in alone}) > 1, "the batch must mix canvas sizes for this to test the masks"
    cut = generate_batch(model, tokenizer, prompts, replace(settings, levels=2), seeds)
    assert cut == [generate(model, tokenizer, p, replace(settings, seed=s, levels=2)) for p, s in zip(prompts, seeds)]


def test_batched_generation_refuses_paths_it_does_not_cover(tiny_generator_config, tokenizer):
    from smolncm.generator.batched import generate_batch

    model = NCMGenerator(tiny_generator_config).eval()
    with pytest.raises(ValueError, match="guidance"):
        generate_batch(model, tokenizer, [[3, 4]], GenerationSettings(guidance=1.5))
