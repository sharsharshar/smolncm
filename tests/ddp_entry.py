"""Entry point for the multi-process tests: `torchrun --nproc_per_node 2 tests/ddp_entry.py <kind> <root>`.

Runs a tiny AR or generator training on CPU (gloo backend) with data made by the test.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

torch.set_num_threads(2)

from smolncm.ar.train import ARTrainConfig, train_ar  # noqa: E402
from smolncm.generator.train import GeneratorTrainConfig, train_generator  # noqa: E402

AR_TINY = dict(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
               num_key_value_heads=2, max_position_embeddings=64)
GENERATOR_TINY = dict(dim=32, layers=2, heads=4, kv_heads=2, ffn_dim=64, corruption=(0.5, 0.4, 0.3))


def main() -> None:
    kind, root = sys.argv[1], Path(sys.argv[2])
    # grad_accum=2 runs the no_sync path for the first micro-batch and the synced one for the last.
    if kind == "ar":
        config = ARTrainConfig(stage="pretrain", steps=6, tokens_per_batch=128, seq_len=16, warmup_steps=1, log_every=2,
                               eval_every=3, checkpoint_every=2, eval_tokens_per_batch=32, eval_batches=2, grad_accum=2)
        train_ar(config, root / "ar", root / "out-ar", "cpu", config_overrides=AR_TINY)
    else:
        config = GeneratorTrainConfig(stage="pretrain", steps=6, tokens_per_batch=512, warmup_steps=1, log_every=2,
                                      eval_every=3, checkpoint_every=2, eval_tokens_per_batch=128, grad_accum=2)
        train_generator(config, root / "tokenizer.pt", root / "pairs", root / "out-generator", "cpu",
                        model_overrides=GENERATOR_TINY)


if __name__ == "__main__":
    main()
