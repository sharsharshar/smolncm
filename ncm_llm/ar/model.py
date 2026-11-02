"""The AR baseline: Hugging Face's Llama with SmolLM2-135M's exact architecture, random weights."""

from transformers import LlamaConfig, LlamaForCausalLM

# From huggingface/smollm text/pretraining/smollm2/config_smollm2_135M.yaml. Kept here, not
# fetched, so building the baseline never depends on the network.
SMOLLM2_135M = dict(
    vocab_size=49_152,
    hidden_size=576,
    intermediate_size=1536,
    num_hidden_layers=30,
    num_attention_heads=9,
    num_key_value_heads=3,
    hidden_act="silu",
    max_position_embeddings=2048,
    rms_norm_eps=1e-5,
    rope_theta=10_000.0,
    tie_word_embeddings=True,
    bos_token_id=0,
    eos_token_id=0,
    initializer_range=1 / 24,
)


def ar_config(**overrides) -> LlamaConfig:
    return LlamaConfig(**{**SMOLLM2_135M, **overrides})


def build_ar(config: LlamaConfig) -> LlamaForCausalLM:
    return LlamaForCausalLM(config)
