"""The causal decoder: a small left-to-right writer over the canvas (DESIGN.md ablation)."""

import torch

from conftest import padded_answers
from smolncm.generator import GenerationSettings, NCMGenerator, generate
from smolncm.tokenizer import NCMTokenizer
from smolncm.tokenizer.causal_decoder import CausalDecoder, CausalDecoderConfig, decoder_loss, random_cutoff_canvas


def _setup(tiny_config, layers=2):
    torch.manual_seed(0)
    tok = NCMTokenizer(tiny_config).eval()
    tok.init_codebooks(padded_answers(tiny_config, batch=16, regions=4, seed=0))
    config = CausalDecoderConfig(vocab_size=tiny_config.vocab_size, canvas_dim=tiny_config.dim, width=32, layers=layers,
                                 context_layers=1, heads=4, ffn_dim=64, pad_id=tiny_config.pad_id)
    return tok, CausalDecoder(config).eval()


def test_each_token_sees_earlier_tokens_and_the_whole_canvas(tiny_config):
    tok, decoder = _setup(tiny_config)
    tokens = padded_answers(tiny_config, batch=1, regions=2, seed=1)
    canvas = tok.quantizer.canvas_from_ids(tok.encode(tokens))
    base = decoder(canvas, tokens)
    changed = tokens.clone()
    changed[0, 5] = (changed[0, 5] + 1) % tiny_config.vocab_size or 1
    after = decoder(canvas, changed)
    assert torch.allclose(base[0, :6], after[0, :6], atol=1e-5), "position i must not see token i or later"
    assert not torch.allclose(base[0, 6], after[0, 6])
    shifted = canvas.clone()
    shifted[0, -1] += 1.0
    assert not torch.allclose(base[0, 0], decoder(shifted, tokens)[0, 0]), "the plan is visible from the first token"


def test_cached_writing_matches_the_full_forward(tiny_config):
    tok, decoder = _setup(tiny_config)
    tokens = padded_answers(tiny_config, batch=1, regions=3, seed=2)
    canvas = tok.quantizer.canvas_from_ids(tok.encode(tokens))
    written = decoder.write(canvas)
    assert len(written) == canvas.shape[1]
    again = decoder(canvas, torch.tensor([written])).argmax(-1)[0].tolist()
    pad = tiny_config.pad_id
    end = written.index(pad) + 1 if pad in written else len(written)
    assert again[:end] == written[:end], "after the first PAD the answer is over and nothing is compared"


def test_cutoff_canvas_matches_decoding_from_the_first_levels(tiny_config):
    tok, _ = _setup(tiny_config)
    tokens = padded_answers(tiny_config, batch=3, regions=2, seed=3)
    canvas, cutoffs = random_cutoff_canvas(tok, tokens, torch.Generator().manual_seed(0), lowest=1)
    ids = tok.encode(tokens)
    for row, k in enumerate(cutoffs.tolist()):
        expected = tok.quantizer.canvas_from_ids([x[row : row + 1] for x in ids[:k]])
        assert torch.allclose(canvas[row], expected[0], atol=1e-5)


def test_a_tiny_decoder_learns_to_write_the_answers_and_generation_uses_it(tiny_config, tiny_generator_config):
    tok, decoder = _setup(tiny_config)
    decoder.train()
    tokens = padded_answers(tiny_config, batch=8, regions=2, seed=4)
    canvas = tok.quantizer.canvas_from_ids(tok.encode(tokens))
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=3e-3)
    for _ in range(300):
        loss = decoder_loss(decoder, canvas, tokens)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    decoder.eval()
    assert decoder.write(canvas[:1]) == tokens[0].tolist()

    torch.manual_seed(0)
    model = NCMGenerator(tiny_generator_config).eval()
    true = tok.encode(tokens[:1])
    settings = GenerationSettings(temperatures=(0.0,) * 4, oracle_ids=tuple(true), causal_decoder=decoder)
    out = generate(model, tok, [3, 4], settings)
    answer = tokens[0].tolist()
    end = answer.index(tiny_config.pad_id) if tiny_config.pad_id in answer else len(answer)
    assert out.tokens == answer[:end]
    assert out.decoder_steps == min(end + 1, len(answer)), "one step per token up to and including the first PAD"
