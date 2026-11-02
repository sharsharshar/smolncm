import pytest
import torch

from ncm_llm.tokenizer import TokenizerConfig

# Tiny test tensors run ~100x slower with torch's default one-thread-per-core here
# (1,138 ms vs 8.7 ms per training step on this 16-thread WSL machine): the threads
# spend their time waiting on each other.
torch.set_num_threads(4)


@pytest.fixture
def tiny_config() -> TokenizerConfig:
    """Small enough to train on CPU in seconds, same structure as the real config."""
    return TokenizerConfig(
        vocab_size=32,
        pad_id=0,
        dim=32,
        region_size=8,
        max_regions=4,
        schedule=(1, 2, 4, 8),
        codebook_sizes=(32, 32, 32, 32),
        decoder_heads=4,
        decoder_dropout=0.0,
        restart_every=25,
    )


@pytest.fixture
def tiny_generator_config(tiny_config: TokenizerConfig):
    from ncm_llm.generator import GeneratorConfig

    return GeneratorConfig.for_tokenizer(
        tiny_config, dim=32, layers=2, heads=4, kv_heads=2, ffn_dim=64, corruption=(0.5, 0.4, 0.3)
    )


def padded_answers(config: TokenizerConfig, batch: int, regions: int, seed: int) -> torch.Tensor:
    """Random answers that end somewhere in the last region, PAD after the end."""
    generator = torch.Generator().manual_seed(seed)
    length = regions * config.region_size
    tokens = torch.randint(1, config.vocab_size, (batch, length), generator=generator)
    ends = torch.randint(length - config.region_size + 1, length + 1, (batch, 1), generator=generator)
    return torch.where(torch.arange(length) < ends, tokens, torch.full_like(tokens, config.pad_id))
