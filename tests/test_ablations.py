import json

import numpy as np

from conftest import padded_answers
from smolncm.ablations import ABLATIONS, SCALES, Inputs, run_ablation
from smolncm.data.buckets import BucketWriter
from test_resume_and_ddp import make_data


def make_tokenizer_data(tiny_config, root):
    for split, seed in (("train", 1), ("val", 2)):
        writer = BucketWriter(tiny_config.region_size, tiny_config.max_regions)
        for regions in range(1, tiny_config.max_regions + 1):
            for row in padded_answers(tiny_config, batch=40, regions=regions, seed=seed * 10 + regions):
                writer.add(row.numpy().astype(np.uint16))
        writer.save(root / "tokenizer-data" / split)


def test_each_kind_of_ablation_runs_and_skips_finished_variants(tiny_config, tmp_path):
    make_data(tiny_config, tmp_path)
    make_tokenizer_data(tiny_config, tmp_path)
    inputs = Inputs(tmp_path / "tokenizer-data", tmp_path / "tokenizer.pt", tmp_path / "pairs", tmp_path / "pairs")
    for name in ("decoder_depth", "corruption", "canvas_mix"):
        results = run_ablation(ABLATIONS[name], SCALES["tiny"], inputs, tmp_path / "out", "cpu")
        assert list(results) == [v.name for v in ABLATIONS[name].variants]
        summary = json.loads((tmp_path / "out" / name / "summary.json").read_text())
        assert summary["results"] == results

    canvas_mix = ABLATIONS["canvas_mix"].variants
    assert all(results[v.name]["level0_within_1"] is not None for v in canvas_mix)
    before = (tmp_path / "out" / "corruption" / "off" / "metrics.json").stat().st_mtime
    run_ablation(ABLATIONS["corruption"], SCALES["tiny"], inputs, tmp_path / "out", "cpu")
    assert (tmp_path / "out" / "corruption" / "off" / "metrics.json").stat().st_mtime == before, "finished variants are reused"


def test_out_of_time_ablation_stops_without_marking_done(tiny_config, tmp_path):
    make_data(tiny_config, tmp_path)
    inputs = Inputs(tmp_path / "unused", tmp_path / "tokenizer.pt", tmp_path / "pairs", tmp_path / "pairs")
    from dataclasses import replace

    scale = replace(SCALES["tiny"], generator_steps=40)
    run_ablation(ABLATIONS["loss_weighting"], scale, inputs, tmp_path / "out", "cpu", deadline=0.0)
    first = tmp_path / "out" / "loss_weighting" / "every-level"
    assert (first / "last.pt").exists() and not (first / "metrics.json").exists()


def test_seed_reruns_give_different_runs(tiny_config, tmp_path):
    # Repeat seeds put error bars on ablation gaps; a seed that changed nothing would fake them.
    make_tokenizer_data(tiny_config, tmp_path)
    inputs = Inputs(tmp_path / "tokenizer-data", tmp_path / "unused", tmp_path / "unused", tmp_path / "unused")
    first, second = (run_ablation(ABLATIONS["nested_dropout"], SCALES["tiny"], inputs, tmp_path / f"seed{s}", "cpu", seed=s)
                     for s in (0, 1))
    assert first != second
