"""Small-scale ablations from DESIGN.md: what each one changes, and how to run it.

Each variant trains at a reduced scale with one setting changed; the first variant of every
ablation is the default. Finished variants are skipped and unfinished ones resume, so a run
that gets killed (to free its GPU) just picks up where it stopped next time.
"""

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

from ncm_llm.generator.batching import CanvasMix
from ncm_llm.generator.train import GeneratorTrainConfig, train_generator
from ncm_llm.tokenizer import TokenizerConfig
from ncm_llm.tokenizer.train import TrainConfig, train


@dataclass(frozen=True)
class Variant:
    name: str
    tokenizer: dict = field(default_factory=dict)  # TokenizerConfig changes
    generator: dict = field(default_factory=dict)  # GeneratorConfig changes
    mix: tuple[float, float, float] | None = None  # SFT canvas mix: exact, too big, too small
    drop_prompts: bool = False


@dataclass(frozen=True)
class Ablation:
    name: str
    stage: str  # "tokenizer": retrain the tokenizer; "generator": pretrain a small generator; "sft": SFT it
    variants: tuple[Variant, ...]
    note: str


ABLATIONS = {a.name: a for a in (
    Ablation("schedule", "tokenizer", (
        Variant("1-2-8-32"),
        Variant("1-8-16-32", tokenizer={"schedule": (1, 8, 16, 32)}),
        Variant("1-2-4-8-16-32", tokenizer={"schedule": (1, 2, 4, 8, 16, 32), "codebook_sizes": (4096,) * 6}),
    ), "positions per region at each level"),
    Ablation("decoder_depth", "tokenizer", (
        Variant("1 layer"), Variant("4 layers", tokenizer={"decoder_layers": 4}),
    ), "a stronger decoder may make the codes lazy"),
    Ablation("nested_dropout", "tokenizer", (
        Variant("50%"), Variant("off", tokenizer={"nested_dropout_p": 0.0}),
    ), "does it really push big decisions into early levels"),
    Ablation("corruption", "generator", (
        Variant("decreasing 65/50/35"),
        Variant("flat 50", generator={"corruption": (0.5, 0.5, 0.5)}),
        Variant("off", generator={"corruption": (0.0, 0.0, 0.0)}),
    ), "training on damaged canvases"),
    Ablation("loss_weighting", "generator", (
        Variant("every level"), Variant("every code", generator={"loss_weighting": "code"}),
    ), "level 1's few hard codes vs level 4's many"),
    Ablation("region_sticker", "generator", (
        Variant("start token"), Variant("plus region sticker", generator={"region_sticker": True}),
    ), "telling level-1 positions apart"),
    Ablation("prompt_pretraining", "generator", (
        Variant("on"), Variant("off", drop_prompts=True),
    ), "does pretraining with prompts make answers depend on the question"),
    Ablation("canvas_mix", "sft", (
        Variant("60/25/15"),
        Variant("80/10/10", mix=(0.8, 0.1, 0.1)),
        Variant("40/35/25", mix=(0.4, 0.35, 0.25)),
    ), "how often SFT canvases are exact, too big, too small"),
)}

# In DESIGN.md's list but not runnable here yet, and why.
NOT_YET = {
    "region_size": "needs tokenizer and generator data prepared at each region size",
    "shrink_expand": "the paper's within-region smoothing isn't implemented",
    "restart_rule": "the split-the-busiest restart rule isn't implemented",
    "prompt_length / canvas_length": "need prompt- and canvas-length modes in the data prep",
    "on_policy": "needs a stage that runs level 0 over the SFT questions",
    "generator_shape": "needs a full-scale run to mean anything",
    "percentile / MORE growth / temperature / guidance / MBR": "inference settings: need the benchmark harness",
}


@dataclass(frozen=True)
class Scale:
    tokenizer_base: dict  # TokenizerConfig fields every tokenizer variant starts from
    generator_base: dict  # GeneratorConfig changes for the small generator
    tokenizer_steps: int
    generator_steps: int
    sft_steps: int
    tokens_per_batch: int
    eval_tokens_per_batch: int


SCALES = {
    # About 65M tokens per tokenizer variant and ~100M per generator variant: minutes each on a B300.
    "small": Scale({}, dict(layers=8, dim=384, heads=6, kv_heads=2, ffn_dim=1024), 2000, 3000, 1000, 32_768, 4096),
    # The laptop rehearsal of the runbook: real data and tokenizer layout, almost no training.
    "rehearsal": Scale({}, dict(dim=64, layers=2, heads=4, kv_heads=2, ffn_dim=128), 3, 3, 2, 2048, 256),
    # Unit tests, with their tiny vocabulary.
    "tiny": Scale(dict(vocab_size=32, pad_id=0, dim=32, region_size=8, max_regions=4, schedule=(1, 2, 4, 8),
                       codebook_sizes=(32,) * 4, decoder_heads=4, decoder_dropout=0.0, restart_every=25),
                  dict(dim=32, layers=2, heads=4, kv_heads=2, ffn_dim=64, corruption=(0.5, 0.4, 0.3)),
                  4, 4, 3, 256, 128),
}


@dataclass(frozen=True)
class Inputs:
    tokenizer_data: Path  # from prepare_tokenizer_data.py
    tokenizer: Path  # trained tokenizer checkpoint, for generator and SFT ablations
    pairs: Path  # generator pretraining pairs
    sft: Path  # SFT pairs


def run_ablation(ablation: Ablation, scale: Scale, inputs: Inputs, out: Path, device: str,
                 deadline: float | None = None, seed: int = 0) -> dict:
    """Run every variant not finished yet; returns {variant: metrics} and writes summary.json."""
    root = out / ablation.name
    results = {}
    for variant in ablation.variants:
        done = root / _slug(variant.name) / "metrics.json"
        if not done.exists():
            metrics = _run_variant(ablation, variant, scale, inputs, root, device, deadline, seed)
            if metrics.get("_stopped_early"):
                break  # out of time: leave it to resume later
            done.write_text(json.dumps(metrics, indent=2))
        results[variant.name] = json.loads(done.read_text())
    (root / "summary.json").write_text(json.dumps({"note": ablation.note, "results": results}, indent=2))
    return results


def _run_variant(ablation, variant, scale, inputs, root, device, deadline, seed) -> dict:
    out = root / _slug(variant.name)
    if ablation.stage == "tokenizer":
        config = TokenizerConfig(**{**scale.tokenizer_base, **variant.tokenizer})
        train_config = TrainConfig(steps=scale.tokenizer_steps, tokens_per_batch=scale.tokens_per_batch,
                                   warmup_steps=max(1, scale.tokenizer_steps // 10), eval_every=scale.tokenizer_steps,
                                   eval_tokens_per_batch=scale.eval_tokens_per_batch, deadline=deadline, seed=seed)
        metrics = train(config, train_config, inputs.tokenizer_data, out, device)
        return _mark(metrics, out)
    pretrain = GeneratorTrainConfig(stage="pretrain", steps=scale.generator_steps, tokens_per_batch=scale.tokens_per_batch,
                                    warmup_steps=max(1, scale.generator_steps // 10), eval_every=scale.generator_steps,
                                    eval_tokens_per_batch=scale.eval_tokens_per_batch, deadline=deadline,
                                    drop_prompts=variant.drop_prompts, seed=seed)
    model = {**scale.generator_base, **variant.generator}
    if ablation.stage == "generator":
        return _mark(train_generator(pretrain, inputs.tokenizer, inputs.pairs, out, device, model_overrides=model), out)
    # SFT ablations share one small pretrained generator, trained once.
    base = root / "_pretrained"
    if not (base / "metrics.json").exists():
        metrics = _mark(train_generator(pretrain, inputs.tokenizer, inputs.pairs, base, device, model_overrides=model), base)
        if metrics.get("_stopped_early"):
            return metrics
        (base / "metrics.json").write_text(json.dumps(metrics))
    sft = replace(pretrain, stage="sft", steps=scale.sft_steps, warmup_steps=max(1, scale.sft_steps // 10),
                  eval_every=scale.sft_steps, drop_prompts=False)
    mix = CanvasMix(*variant.mix) if variant.mix else CanvasMix()
    return _mark(train_generator(sft, inputs.tokenizer, inputs.sft, out, device, init_from=base / "generator.pt", mix=mix), out)


def _mark(metrics: dict, out: Path) -> dict:
    """Flag a run that stopped at the deadline instead of finishing."""
    log = out / "log.jsonl"
    stopped = log.exists() and any('"stopped_early": true' in line for line in log.read_text().splitlines()[-3:])
    return {**metrics, "_stopped_early": True} if stopped else metrics


def _slug(name: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in name.lower()).strip("-")
