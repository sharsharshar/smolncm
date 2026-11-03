import json

import numpy as np
import torch

from conftest import padded_answers
from smolncm.data.buckets import BucketWriter
from smolncm.tokenizer import NCMTokenizer
from smolncm.tokenizer.evaluate import end_positions, evaluate
from smolncm.tokenizer.train import TrainConfig, lr_at, train


def test_end_position_is_first_pad_or_length():
    tokens = torch.tensor([[5, 6, 0, 0], [5, 0, 7, 0], [5, 6, 7, 8]])
    assert end_positions(tokens, pad_id=0).tolist() == [2, 1, 4]


def test_lr_warms_up_then_decays_to_the_floor():
    config = TrainConfig(steps=100, warmup_steps=10, lr=1.0, min_lr_ratio=0.1)
    assert lr_at(0, config) == 0.1 and lr_at(9, config) == 1.0
    assert abs(lr_at(99, config) - 0.1) < 1e-3


def test_evaluate_reports_every_metric(tiny_config):
    torch.manual_seed(0)
    model = NCMTokenizer(tiny_config).train()
    batches = [padded_answers(tiny_config, batch=16, regions=r, seed=r) for r in (1, 4)]
    model.init_codebooks(batches[1])

    metrics = evaluate(model, batches)

    assert len(metrics["accuracy_by_levels"]) == tiny_config.num_levels
    assert all(0 <= m <= 1 for m in metrics["coverage"] + metrics["effective_usage"])
    assert model.training, "evaluate must restore training mode"


def test_train_end_to_end_writes_checkpoint_and_log(tiny_config, tmp_path):
    for split, seed in (("train", 1), ("val", 2)):
        writer = BucketWriter(tiny_config.region_size, tiny_config.max_regions)
        for regions in range(1, tiny_config.max_regions + 1):
            for row in padded_answers(tiny_config, batch=40, regions=regions, seed=seed * 10 + regions):
                writer.add(row.numpy().astype(np.uint16))
        writer.save(tmp_path / "data" / split)

    config = TrainConfig(steps=6, tokens_per_batch=256, warmup_steps=2, log_every=2, eval_every=3,
                         eval_tokens_per_batch=128, init_sequences=40)
    metrics = train(tiny_config, config, tmp_path / "data", tmp_path / "out", device="cpu")

    checkpoint = torch.load(tmp_path / "out" / "tokenizer.pt", weights_only=False)
    assert checkpoint["step"] == 6 and checkpoint["metrics"] == metrics
    records = [json.loads(line) for line in (tmp_path / "out" / "log.jsonl").read_text().splitlines()]
    assert sum("eval" in r for r in records) == 2
