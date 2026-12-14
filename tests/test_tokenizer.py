import pytest
import torch

from conftest import padded_answers
from smolncm.tokenizer import MultiscaleQuantizer, NCMTokenizer, TokenizerConfig
from smolncm.tokenizer.kmeans import kmeans


def test_regions_are_independent(tiny_config):
    torch.manual_seed(0)
    tokenizer = NCMTokenizer(tiny_config).eval()
    tokens = padded_answers(tiny_config, batch=16, regions=4, seed=1)
    tokenizer.init_codebooks(tokens)

    full = tokenizer.encode(tokens)
    first_three = tokenizer.encode(tokens[:, : 3 * tiny_config.region_size])

    for level, positions in enumerate(tiny_config.schedule):
        assert torch.equal(full[level][:, : 3 * positions], first_three[level]), f"level {level + 1}"


def test_shapes_loss_and_gradients(tiny_config):
    torch.manual_seed(0)
    tokenizer = NCMTokenizer(tiny_config).train()
    tokens = padded_answers(tiny_config, batch=4, regions=3, seed=2)

    out = tokenizer(tokens)

    assert out.logits.shape == (4, 24, tiny_config.vocab_size)
    assert [ids.shape for ids in out.ids] == [(4, 3), (4, 6), (4, 12), (4, 24)]
    assert torch.isfinite(out.loss)
    out.loss.backward()
    assert tokenizer.embedding.weight.grad is not None
    assert tokenizer.embedding.weight.grad.abs().sum() > 0


def test_decode_accepts_partial_levels(tiny_config):
    tokenizer = NCMTokenizer(tiny_config).eval()
    tokens = padded_answers(tiny_config, batch=2, regions=2, seed=3)
    ids = tokenizer.encode(tokens)
    for levels in range(1, tiny_config.num_levels + 1):
        assert tokenizer.decode(ids[:levels]).shape == (2, 16, tiny_config.vocab_size)


@pytest.mark.parametrize("length", [0, 12, 40])
def test_rejects_lengths_that_are_not_whole_regions(tiny_config, length):
    tokenizer = NCMTokenizer(tiny_config)
    with pytest.raises(ValueError):
        tokenizer.encode(torch.zeros(1, length, dtype=torch.long))


def test_config_rejects_schedule_not_ending_at_one_token_per_position():
    with pytest.raises(ValueError):
        TokenizerConfig(schedule=(1, 2, 8, 16))


def test_config_allows_repeated_levels_but_not_shrinking_ones():
    # A repeated level is another residual pass at the same resolution: more codes per token
    # without a finer grid. A shrinking schedule has no meaning.
    TokenizerConfig(schedule=(1, 2, 8, 32, 32), codebook_sizes=(4096,) * 5)
    with pytest.raises(ValueError):
        TokenizerConfig(schedule=(1, 8, 2, 32), codebook_sizes=(4096,) * 4)


def test_repeated_final_level_trains_and_decodes(tiny_config):
    from dataclasses import replace

    config = replace(tiny_config, schedule=(1, 2, 4, 8, 8), codebook_sizes=(32,) * 5)
    torch.manual_seed(0)
    tokenizer = NCMTokenizer(config).train()
    tokens = padded_answers(config, batch=16, regions=2, seed=1)
    tokenizer.init_codebooks(tokens)
    out = tokenizer(tokens)
    out.loss.backward()
    ids = tokenizer.eval().encode(tokens)
    assert [i.shape[1] for i in ids] == [2, 4, 8, 16, 16]
    assert tokenizer.decode(ids).shape == (16, 16, config.vocab_size)


def test_learns_to_reconstruct(tiny_config):
    torch.manual_seed(0)
    tokenizer = NCMTokenizer(tiny_config).train()
    tokens = padded_answers(tiny_config, batch=64, regions=4, seed=4)
    tokenizer.init_codebooks(tokens)
    optimizer = torch.optim.AdamW(tokenizer.parameters(), lr=3e-3)

    for _ in range(300):
        loss = tokenizer(tokens).loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    tokenizer.eval()
    accuracy = (tokenizer(tokens).logits.argmax(-1) == tokens).float().mean().item()
    assert accuracy > 0.95, f"reconstruction accuracy {accuracy:.3f}"


def test_kmeans_finds_separated_clusters():
    generator = torch.Generator().manual_seed(0)
    means = torch.tensor([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    points = torch.cat([m + 0.1 * torch.randn(200, 2, generator=generator) for m in means])

    centers = kmeans(points, k=3, generator=generator)

    for mean in means:
        assert (centers - mean).norm(dim=1).min() < 0.1


def test_dead_entries_move_onto_the_data():
    quantizer = MultiscaleQuantizer(
        dim=2, group_sizes=(1,), codebook_sizes=(4,), ema_decay=0.5, dead_fraction=0.5, restart_every=1
    )
    quantizer.set_codebook(0, torch.tensor([[0.0, 0.0], [1.0, 1.0], [100.0, 100.0], [-100.0, 100.0]]))
    generator = torch.Generator().manual_seed(0)
    data = torch.cat([torch.zeros(1, 32, 2), torch.ones(1, 32, 2)], dim=1)
    data = data + 0.05 * torch.randn(data.shape, generator=generator)

    for _ in range(10):
        quantizer(data, update=True)

    assert quantizer.codebook(0).abs().max() < 2.0


def test_a_dead_fraction_of_zero_turns_restarts_off():
    quantizer = MultiscaleQuantizer(
        dim=2, group_sizes=(1,), codebook_sizes=(4,), ema_decay=0.5, dead_fraction=0.0, restart_every=1
    )
    far = torch.tensor([[100.0, 100.0], [-100.0, 100.0]])
    quantizer.set_codebook(0, torch.cat([torch.tensor([[0.0, 0.0], [1.0, 1.0]]), far]))
    generator = torch.Generator().manual_seed(0)
    data = torch.cat([torch.zeros(1, 32, 2), torch.ones(1, 32, 2)], dim=1)
    data = data + 0.05 * torch.randn(data.shape, generator=generator)

    for _ in range(10):
        quantizer(data, update=True)

    # The unused entries decay toward zero under the moving average but are never re-seeded
    # onto the data, so their direction survives.
    unused = quantizer.codebook(0)[2:]
    assert torch.allclose(unused / unused.norm(dim=1, keepdim=True), far / far.norm(dim=1, keepdim=True), atol=1e-4)


def _fixed_config(tiny_config, **overrides):
    from dataclasses import replace

    return replace(tiny_config, prequant_norm=True, tie_output=False, level_filter=True, ema_decay=0.95, **overrides)


def test_fixes_keep_regions_independent(tiny_config):
    # The normalization is per position and the level filter stays inside a region, so
    # BLANK can still drop trailing regions without changing the codes before them.
    config = _fixed_config(tiny_config)
    torch.manual_seed(0)
    tokenizer = NCMTokenizer(config).eval()
    tokens = padded_answers(config, batch=16, regions=4, seed=1)
    tokenizer.init_codebooks(tokens)
    full = tokenizer.encode(tokens)
    first_three = tokenizer.encode(tokens[:, : 3 * config.region_size])
    for level, positions in enumerate(config.schedule):
        assert torch.equal(full[level][:, : 3 * positions], first_three[level]), f"level {level + 1}"


def test_untied_output_has_its_own_weights(tiny_config):
    tokenizer = NCMTokenizer(_fixed_config(tiny_config))
    assert tokenizer.decoder.output.weight.data_ptr() != tokenizer.embedding.weight.data_ptr()


def test_level_filter_trains_and_decoding_matches_encoding(tiny_config):
    config = _fixed_config(tiny_config)
    torch.manual_seed(0)
    tokenizer = NCMTokenizer(config).train()
    # 16 x 3 regions = 48 level-1 vectors: k-means needs at least one per codebook entry (32).
    tokens = padded_answers(config, batch=16, regions=3, seed=2)
    tokenizer.init_codebooks(tokens)
    tokenizer(tokens).loss.backward()
    assert tokenizer.quantizer.filters[1].conv.weight.grad.abs().sum() > 0
    # Rebuilding from codes must give the canvas the encoder used, filter included.
    tokenizer.eval()
    with torch.no_grad():
        encoding = tokenizer.quantizer(tokenizer.embed(tokens))
        rebuilt = tokenizer.quantizer.canvas_from_ids(encoding.ids)
    assert torch.allclose(rebuilt, torch.stack(encoding.contributions).sum(0), atol=1e-5)


def test_fixed_tokenizer_learns_to_reconstruct(tiny_config):
    config = _fixed_config(tiny_config)
    torch.manual_seed(0)
    tokenizer = NCMTokenizer(config).train()
    tokens = padded_answers(config, batch=64, regions=4, seed=4)
    tokenizer.init_codebooks(tokens)
    optimizer = torch.optim.AdamW(tokenizer.parameters(), lr=3e-3)
    for _ in range(300):
        loss = tokenizer(tokens).loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    tokenizer.eval()
    accuracy = (tokenizer(tokens).logits.argmax(-1) == tokens).float().mean().item()
    assert accuracy > 0.95, f"reconstruction accuracy {accuracy:.3f}"


FINE_STEPS = (1, 2, 3, 4, 6, 8)  # 3 and 6 do not divide the tiny region of 8 tokens


def test_schedule_entries_must_divide_the_region_unless_interpolating(tiny_config):
    from dataclasses import replace

    with pytest.raises(ValueError, match="divide"):
        replace(tiny_config, schedule=FINE_STEPS, codebook_sizes=(32,) * 6)
    replace(tiny_config, schedule=FINE_STEPS, codebook_sizes=(32,) * 6, interpolate=True)


def test_interpolation_never_reaches_across_a_region_boundary():
    from smolncm.tokenizer.multiscale import expand_regions, shrink_regions

    torch.manual_seed(0)
    x = torch.randn(2, 24, 5)  # three regions of 8
    changed = x.clone()
    changed[:, 16:] += 1.0
    for per_region in (1, 3, 6, 8):
        small, small_changed = shrink_regions(x, per_region, 8), shrink_regions(changed, per_region, 8)
        assert small.shape == (2, 3 * per_region, 5)
        assert torch.equal(small[:, : 2 * per_region], small_changed[:, : 2 * per_region])
        big, big_changed = expand_regions(small, per_region, 8), expand_regions(small_changed, per_region, 8)
        assert big.shape == x.shape
        assert torch.equal(big[:, :16], big_changed[:, :16])
    # One position per token is the identity both ways, and whole divisors shrink by plain averaging.
    assert torch.equal(shrink_regions(x, 8, 8), x) and torch.equal(expand_regions(x, 8, 8), x)
    assert torch.allclose(shrink_regions(x, 2, 8), x.reshape(2, 6, 4, 5).mean(dim=2), atol=1e-6)


def test_interpolating_tokenizer_keeps_regions_independent_and_learns(tiny_config):
    from dataclasses import replace

    torch.manual_seed(0)
    config = replace(tiny_config, schedule=FINE_STEPS, codebook_sizes=(32,) * 6, interpolate=True,
                     prequant_norm=True, tie_output=False, level_filter=True)
    tokenizer = NCMTokenizer(config)
    tokens = padded_answers(config, batch=16, regions=4, seed=1)
    tokenizer.init_codebooks(tokens)
    optimizer = torch.optim.AdamW(tokenizer.parameters(), lr=3e-3)
    tokenizer.train()
    for _ in range(150):
        loss = tokenizer(tokens).loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    tokenizer.eval()
    full = tokenizer.encode(tokens)
    assert [ids.shape[1] for ids in full] == [4 * n for n in FINE_STEPS]
    first_three = tokenizer.encode(tokens[:, : 3 * config.region_size])
    for level, positions in enumerate(FINE_STEPS):
        assert torch.equal(full[level][:, : 3 * positions], first_three[level]), f"level {level + 1}"
    assert (tokenizer.decode(full).argmax(-1) == tokens).float().mean() > 0.9


def _encoder_config(tiny_config, **overrides):
    return _fixed_config(tiny_config, encoder_layers=2, **overrides)


def test_default_tokenizer_has_no_encoder(tiny_config):
    # Checkpoints trained before the encoder existed must load with strict key matching.
    assert tiny_config.encoder_layers == 0
    assert not any(key.startswith("encoder") for key in NCMTokenizer(tiny_config).state_dict())


def test_encoder_gives_a_token_a_vector_that_depends_on_its_region(tiny_config):
    config = _encoder_config(tiny_config)
    torch.manual_seed(0)
    tokenizer = NCMTokenizer(config).eval()
    tokens = padded_answers(config, batch=4, regions=2, seed=1)
    changed = tokens.clone()
    changed[:, 1] = (changed[:, 1] % (config.vocab_size - 1)) + 1  # a different, non-pad neighbour
    before, after = tokenizer.embed(tokens), tokenizer.embed(changed)
    # Same token at position 0, different neighbour: the encoder is what makes the code
    # targets a function of context rather than a fixed hash of each word.
    assert not torch.allclose(before[:, 0], after[:, 0], atol=1e-5)
    # The next region saw no change at all.
    assert torch.equal(before[:, config.region_size :], after[:, config.region_size :])


def test_encoder_keeps_regions_independent(tiny_config):
    # BLANK and MORE rely on a region's codes not depending on the regions after it.
    config = _encoder_config(tiny_config)
    torch.manual_seed(0)
    tokenizer = NCMTokenizer(config).eval()
    tokens = padded_answers(config, batch=16, regions=4, seed=1)
    tokenizer.init_codebooks(tokens)
    full = tokenizer.encode(tokens)
    first_three = tokenizer.encode(tokens[:, : 3 * config.region_size])
    for level, positions in enumerate(config.schedule):
        assert torch.equal(full[level][:, : 3 * positions], first_three[level]), f"level {level + 1}"


def test_encoder_tokenizer_learns_to_reconstruct(tiny_config):
    torch.manual_seed(0)
    config = _encoder_config(tiny_config, decoder_layers=2)
    tokenizer = NCMTokenizer(config)
    tokens = padded_answers(config, batch=64, regions=2, seed=3)
    tokenizer.init_codebooks(tokens)
    optimizer = torch.optim.AdamW(tokenizer.parameters(), lr=3e-3)
    tokenizer.train()
    for step in range(300):
        loss = tokenizer(tokens).loss
        optimizer.zero_grad()
        loss.backward()
        if step == 0:
            grads = [p.grad for name, p in tokenizer.named_parameters() if name.startswith("encoder")]
            assert grads and all(g is not None and g.abs().sum() > 0 for g in grads)
        optimizer.step()
    tokenizer.eval()
    predicted = tokenizer.decode(tokenizer.encode(tokens)).argmax(-1)
    assert (predicted == tokens).float().mean() > 0.9


def test_levels_can_have_different_codebook_sizes(tiny_config):
    from dataclasses import replace

    torch.manual_seed(0)
    config = replace(tiny_config, schedule=(1, 2, 4, 8, 8), codebook_sizes=(32, 32, 32, 32, 8))
    tokenizer = NCMTokenizer(config)
    tokens = padded_answers(config, batch=32, regions=2, seed=3)
    tokenizer.init_codebooks(tokens)
    tokenizer.train()
    tokenizer(tokens).loss.backward()
    ids = tokenizer.eval().encode(tokens)
    assert int(ids[-1].max()) < 8 and int(ids[-2].max()) < 32
    assert tokenizer.decode(ids).shape == (32, 16, config.vocab_size)
