"""Paper figures from the first B300 node run, in the style of the NCM paper (arXiv 2610.14162).
runs/ is gitignored, so every plotted number is also written to figures/numbers.json.

    uv run --group figures python scripts/make_figures.py
"""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

RUNS = Path("runs")
OUT = Path("figures")

# Colors, line widths, dashes and fonts read from the vector data of the NCM paper's figures.
RAMP6 = ("#f5cf73", "#edb238", "#e09a0e", "#b87a00", "#8a5a00", "#5e3d00")  # ordered variants, light to dark
RAMP4 = ("#f2c14e", "#e09a0e", "#a86f00", "#5e3d00")
GOLD, GOLD_EDGE = "#a86f00", "#5e3d00"  # single-series color and its marker edge
GRAY, DARK_GRAY = "#8c8c8c", "#4a4a4a"
INK, LABEL, GRID = "#111111", "#4a4a4a", "#bfbfbf"
ANNOTATE = "#7a5200"  # the paper's dark gold for value labels

SEEDED_SCHEDULES = ("1-2-8-32", "1-8-16-32", "1-2-4-8-16-32")
EXTRA_SCHEDULES = ("1-8-32", "1-16-32", "1-4-16-32", "1-4-8-16-32")
PANEL = (6.6, 2.15)  # three panels per row, as in the paper's appendix


def style() -> None:
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.3, "axes.labelsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 6.5, "legend.frameon": False,
        "axes.edgecolor": INK, "axes.linewidth": 0.8, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "axes.titlepad": 5, "xtick.color": INK, "ytick.color": INK, "xtick.labelcolor": LABEL,
        "ytick.labelcolor": LABEL, "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.45, "grid.linestyle": (0, (4, 4)), "axes.axisbelow": True,
        "lines.linewidth": 1.1, "lines.markersize": 4.2, "lines.markeredgewidth": 0.5,
        "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def seeds(ablation: str, variant: str) -> list[dict]:
    """Metrics of one variant for every seed that finished (seed 0 lives in runs/ablations)."""
    found = []
    for root in ("ablations", "ablations-seed1", "ablations-seed2"):
        path = RUNS / root / ablation / variant / "metrics.json"
        if path.exists():
            found.append(load(path))
    return found


def read_log(path: Path) -> tuple[list[dict], list[dict]]:
    """Train and eval records; after a resume the later run wins for a repeated step."""
    train, evals = {}, {}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        (evals if "eval" in record else train)[record["step"]] = record
    return [train[s] for s in sorted(train)], [evals[s] for s in sorted(evals)]


def smooth(values: list[float], alpha: float = 0.15) -> np.ndarray:
    out, level = [], values[0]
    for v in values:
        level = alpha * v + (1 - alpha) * level
        out.append(level)
    return np.array(out)


def figure(captions: tuple[str, ...], widths=None, caption_y=-0.42):
    fig, axes = plt.subplots(1, len(captions), figsize=PANEL, gridspec_kw={"width_ratios": widths} if widths else None)
    for ax, caption in zip(axes, captions):
        ax.text(0.5, caption_y, caption, transform=ax.transAxes, ha="center", va="top", fontsize=8, color=LABEL)
    return fig, axes


def save(fig, name: str) -> None:
    fig.tight_layout(w_pad=1.6)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)


def line(ax, x, y, color, edge=None, **kwargs):
    return ax.plot(x, y, color=color, marker="o", markerfacecolor=color, markeredgecolor=edge or INK, **kwargs)


def end_label(ax, x, y, text, color, dx=3, dy=0, **kwargs) -> None:
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", va="center", fontsize=5.6,
                color=color, **kwargs)


def bars(ax, labels, means, colors, per_seed=None, fmt="{:.1f}") -> None:
    x = np.arange(len(labels))
    ax.bar(x, means, width=0.72, color=colors, edgecolor="none", zorder=2)
    tops = [max([m, *(per_seed[i] if per_seed else [])]) for i, m in enumerate(means)]
    for xi, m, top in zip(x, means, tops):
        ax.annotate(fmt.format(m), (xi, top if m >= 0 else m), xytext=(0, 2 if m >= 0 else -2), textcoords="offset points",
                    ha="center", va="bottom" if m >= 0 else "top", fontsize=5.6, color=ANNOTATE)
    if per_seed:
        for xi, values in zip(x, per_seed):
            if len(values) > 1:
                ax.scatter([xi] * len(values), values, s=5, color=INK, zorder=3, linewidth=0)
    ax.set_xticks(x, labels)
    ax.grid(axis="x", visible=False)


def fig_schedules(numbers: dict) -> None:
    acc = {n: [m["accuracy_by_levels"] for m in seeds("schedule", n)] for n in SEEDED_SCHEDULES}
    acc |= {n: [m["accuracy_by_levels"] for m in seeds("schedule_more", n)] for n in EXTRA_SCHEDULES}
    cov = {n: [m["coverage"] for m in seeds("schedule", n)] for n in SEEDED_SCHEDULES}
    numbers["tokenizer_schedules"] = {"accuracy_by_level": acc, "coverage_by_level": cov}

    fig, (a, b, c) = figure(("(a) Final reconstruction", "(b) Reconstruction by level", "(c) Codebook use by level"),
                            widths=(1.35, 1, 1))
    order = sorted(acc, key=lambda n: -np.mean([r[-1] for r in acc[n]]))
    # Gold: the level before full resolution has 8 codes per region; gray: 16.
    colors = [RAMP6[3] if n.split("-")[-2] == "8" else GRAY for n in order]
    bars(a, order, [100 * np.mean([r[-1] for r in acc[n]]) for n in order], colors,
         [[100 * r[-1] for r in acc[n]] for n in order])
    a.set_ylim(68, 78.5)
    a.set_ylabel("Recon. acc. (%) ↑")
    a.set_title("Full-depth reconstruction")
    a.set_xticks([])
    for i, name in enumerate(order):
        a.text(i, 68.4, name, rotation=90, ha="center", va="bottom", fontsize=5.4, color="white")
    a.set_xlabel("Level schedule (codes per region)")

    for ax, data, title, ylabel in ((b, acc, "Tokenizer reconstruction", "Recon. acc. (%) ↑"),
                                    (c, cov, "Codebook utilization", "Entries used (%)")):
        for name, color in zip(SEEDED_SCHEDULES, (RAMP4[0], RAMP4[2], RAMP4[3])):
            levels = [int(p) for p in name.split("-")]
            mean = 100 * np.mean(data[name], axis=0)
            line(ax, levels, mean, color, edge=GOLD_EDGE)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"])
        ax.minorticks_off()
        ax.set_xlabel("Codes per region")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(0, 100)
    for name, color in zip(SEEDED_SCHEDULES, (RAMP4[0], RAMP4[2], RAMP4[3])):
        b.plot([], [], color=color, marker="o", markeredgecolor=GOLD_EDGE, label=name)
    b.legend(loc="upper left", handlelength=1.2, fontsize=5.8, labelspacing=0.25)
    save(fig, "tokenizer_schedules")


def fig_tokenizer_ablations(numbers: dict) -> None:
    dropout = {v: seeds("nested_dropout", v) for v in ("50", "off")}
    depth = {v: seeds("decoder_depth", v) for v in ("1-layer", "4-layers")}
    keep = ("accuracy_by_levels", "coverage", "end_accuracy")
    numbers["nested_dropout"] = {v: [{k: m[k] for k in keep} for m in ms] for v, ms in dropout.items()}
    numbers["decoder_depth"] = {v: [{k: m[k] for k in keep} for m in ms] for v, ms in depth.items()}

    fig, (a, b, c) = figure(("(a) Reconstruction", "(b) Utilization", "(c) Decoder depth"))
    levels = [1, 2, 8, 32]
    for ax, key, title, ylabel in ((a, "accuracy_by_levels", "Tokenizer reconstruction", "Recon. acc. (%) ↑"),
                                   (b, "coverage", "Codebook utilization", "Entries used (%)")):
        for variant, color, edge, label in (("50", GOLD, GOLD_EDGE, "nested dropout 50%"), ("off", GRAY, DARK_GRAY, "none")):
            mean = 100 * np.mean([m[key] for m in dropout[variant]], axis=0)
            line(ax, levels, mean, color, edge=edge, label=label)
        ax.set_xscale("log", base=2)
        ax.set_xticks(levels, [str(l) for l in levels])
        ax.minorticks_off()
        ax.set_ylim(0, 100)
        ax.set_xlabel("Codes per region")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    a.legend(loc="upper left", handlelength=1.6)

    labels, means, spread, colors = [], [], [], []
    for metric, key in (("acc.", "accuracy_by_levels"), ("util.", "coverage")):
        for variant, color in (("1-layer", RAMP4[1]), ("4-layers", RAMP4[3])):
            values = [100 * m[key][-1] for m in depth[variant]]
            labels.append(f"{variant.split('-')[0]}L {metric}")
            means.append(np.mean(values))
            spread.append(values)
            colors.append(color)
    bars(c, labels, means, colors, spread)
    c.set_ylim(0, 100)
    c.set_ylabel("Full depth (%)")
    c.set_title("1 vs 4 decoder layers")
    c.tick_params(axis="x", labelsize=6.5)
    save(fig, "tokenizer_ablations")


SWEEP = (("a_2k_5e-4", "2k, 5e-4"), ("d_4k_5e-4", "4k, 5e-4"), ("b_6k_3e-4", "6k, 3e-4"),
         ("c_6k_1.5e-4", "6k, 1.5e-4"), ("e_10k_1e-4", "10k, 1e-4"))
SWEEP_COLORS = (RAMP6[0], RAMP6[1], RAMP6[2], RAMP6[4], RAMP6[5])


def fig_lr_sweep(numbers: dict) -> None:
    fig, (a, b, c) = figure(("(a) Training", "(b) Reconstruction", "(c) Answer end"))
    finals = {}
    for (run, label), color in zip(SWEEP, SWEEP_COLORS):
        train, evals = read_log(RUNS / "tok-sweep" / run / "log.jsonl")
        steps = [r["step"] / 1000 for r in train]
        curve = smooth([r["reconstruction"] for r in train])
        a.plot(steps, curve, color=color, linewidth=1.1, label=label)
        last = evals[-1]["eval"]
        finals[label] = {"full_depth_accuracy": last["accuracy_by_levels"][-1], "end_accuracy": last["end_accuracy"]}
    numbers["tokenizer_lr_sweep"] = finals
    a.set_ylim(3.8, 5.2)
    a.set_xlim(0, 10.3)
    a.legend(loc="upper right", handlelength=1.4, labelspacing=0.25, fontsize=5.8)
    a.set_xlabel("Training step (k)")
    a.set_ylabel("Recon. loss (nats) ↓")
    a.set_title("Over training")

    labels = [label for _, label in SWEEP]
    for ax, key, title, ylabel, ylim in ((b, "full_depth_accuracy", "Full-depth reconstruction", "Recon. acc. (%) ↑", (70, 80)),
                                         (c, "end_accuracy", "End-of-answer detection", "End acc. (%) ↑", (0, 100))):
        bars(ax, [l.replace(", ", "\n") for l in labels], [100 * finals[l][key] for l in labels], SWEEP_COLORS)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.tick_params(axis="x", labelsize=6)
    fig.text(0.5, 0.0, "Labels: training steps, peak learning rate.", ha="center", fontsize=6.5, color=LABEL)
    save(fig, "tokenizer_lr_sweep")


GENERATOR_VARIANTS = (
    ("corruption", "decreasing-65-50-35", "recipe"),
    ("corruption", "flat-50", "flat\ncorr."),
    ("corruption", "off", "no\ncorr.*"),
    ("loss_weighting", "every-code", "code\nloss"),
    ("region_sticker", "plus-region-sticker", "plus\nsticker"),
    ("prompt_pretraining", "off", "no\nprompt"),
)


def fig_generator_ablations(numbers: dict) -> None:
    metrics = {label: seeds(ablation, variant)[0] for ablation, variant, label in GENERATOR_VARIANTS}
    repeat = load(RUNS / "ablations-seed1" / "loss_weighting" / "every-level" / "metrics.json")
    noise = abs(repeat["level_accuracy"][-1] - metrics["recipe"]["level_accuracy"][-1])
    numbers["generator_ablations"] = {"metrics": {k.replace("\n", " "): v for k, v in metrics.items()},
                                      "baseline_seed1": repeat, "seed_noise_fine_accuracy": noise}

    fig, (a, b, c) = figure(("(a) Finest level", "(b) Use of the prompt", "(c) Loss by level"), widths=(1.65, 1.65, 0.9), caption_y=-0.46)
    labels = [label for *_, label in GENERATOR_VARIANTS]
    colors = [GOLD_EDGE] + [GRAY] * (len(labels) - 1)
    base = 100 * metrics["recipe"]["level_accuracy"][-1]
    a.axhspan(base - 100 * noise, base + 100 * noise, color=RAMP6[0], alpha=0.35, zorder=1, linewidth=0)
    bars(a, labels, [100 * metrics[l]["level_accuracy"][-1] for l in labels], colors)
    a.set_ylim(25, 42)
    a.set_ylabel("Code acc. (%) ↑")
    a.set_title("Finest-level accuracy")

    bars(b, labels, [metrics[l]["prompt_dependence"] for l in labels], colors, fmt="{:.3f}")
    b.axhline(0, color=INK, linewidth=0.6)
    b.set_ylim(-0.03, 0.04)
    b.set_ylabel("Prompt dep. (nats) ↑")
    b.set_title("Loss rise without prompt")
    for ax in (a, b):
        ax.tick_params(axis="x", labelsize=5.4)

    levels = [1, 2, 8, 32]
    for label, color, edge in (("recipe", GOLD, GOLD_EDGE), ("no\nprompt", GRAY, DARK_GRAY), ("code\nloss", RAMP6[1], GOLD_EDGE)):
        line(c, levels, metrics[label]["level_loss"], color, edge=edge, label=label.replace("\n", " "))
    c.set_xscale("log", base=2)
    c.set_xticks(levels, [str(l) for l in levels])
    c.minorticks_off()
    c.set_xlabel("Codes per region")
    c.set_ylabel("Val. loss (nats) ↓")
    c.set_title("Validation loss")
    c.legend(loc="lower left", handlelength=1.6)
    fig.text(0.5, 0.0, f"Small 8-layer generator, one seed. Shaded: baseline seed spread ({100 * noise:.1f} points). "
             "* Teacher-forced evaluation cannot show the benefit of corruption.", ha="center", fontsize=6.5, color=LABEL)
    save(fig, "generator_ablations")


def fig_canvas_mix(numbers: dict) -> None:
    mixes = (("80-10-10", "80/10/10"), ("60-25-15", "60/25/15"), ("40-35-25", "40/35/25"))
    keys = (("blank_accuracy", "BLANK accuracy", "(a) Trimming"), ("more_accuracy", "MORE accuracy", "(b) Too-small canvas"),
            ("level0_within_1", "Length within 1 region", "(c) Length prediction"))
    data = {mix: {k: [m[k] for m in seeds("canvas_mix", mix)] for k, *_ in keys} for mix, _ in mixes}
    numbers["canvas_mix"] = data

    fig, axes = figure(tuple(caption for *_, caption in keys))
    colors = (RAMP4[0], RAMP4[2], RAMP4[3])  # less to more wrong-sized canvases
    for ax, (key, title, _) in zip(axes, keys):
        per_seed = [[100 * v for v in data[mix][key]] for mix, _ in mixes]
        bars(ax, [label for _, label in mixes], [np.mean(v) for v in per_seed], colors, per_seed)
        ax.set_ylim(0, 100)
        ax.set_title(title)
        ax.tick_params(axis="x", labelsize=6.5)
    axes[0].set_ylabel("Accuracy (%) ↑")
    fig.text(0.5, 0.0, "SFT canvas mix: exact / too big / too small. Small generator; dots: seeds (60/25/15 has two). "
             "Seed spread on (b) and (c) is about 15-19 points.", ha="center", fontsize=6.5, color=LABEL)
    save(fig, "canvas_mix")


def fig_training(numbers: dict) -> None:
    ncm, ncm_eval = read_log(RUNS / "ncm-pretrain" / "log.jsonl")
    ar, ar_eval = read_log(RUNS / "ar-pretrain" / "log.jsonl")
    sft, sft_eval = read_log(RUNS / "ncm-sft" / "log.jsonl")
    numbers["ncm_pretrain_eval"], numbers["ar_pretrain_eval"], numbers["ncm_sft_eval"] = ncm_eval, ar_eval, sft_eval

    fig, (a, b, c) = figure(("(a) NCM generator", "(b) AR baseline", "(c) NCM SFT"))
    steps = [r["step"] / 1000 for r in ncm]
    for i, (name, color) in enumerate(zip(("1", "2", "8", "32"), RAMP4)):
        curve = smooth([r["levels"][i] for r in ncm])
        a.plot(steps, curve, color=color)
        end_label(a, steps[-1], curve[-1], f"{name}/region", color, dy={"2": 3, "8": -3}.get(name, 0))
    a.set_xlim(0, 9.3)
    a.set_ylim(3.5, 8.5)
    a.set_xlabel("Training step (k)")
    a.set_ylabel("Train loss (nats/code) ↓")
    a.set_title("Pretraining, by level")

    tokens = [r["step"] * 131_072 / 1e9 for r in ar]
    b.plot(tokens, smooth([r["loss"] for r in ar]), color=GRAY, label="train")
    line(b, [r["step"] * 131_072 / 1e9 for r in ar_eval], [r["eval"]["loss"] for r in ar_eval], GOLD, edge=GOLD_EDGE,
         label="validation")
    b.set_ylim(2, 4.5)
    b.set_xlabel("Training tokens (billions)")
    b.set_ylabel("Loss (nats/token) ↓")
    b.set_title("Pretraining")
    b.legend(loc="upper right", handlelength=1.6)

    steps = [r["step"] for r in sft]
    c.plot(steps, smooth([r["level0"] for r in sft], alpha=0.4), color=RAMP6[5], label="length (level 0)")
    c.plot(steps, smooth([r["levels"][-1] for r in sft], alpha=0.4), color=RAMP6[2], label="finest level")
    c.set_xlabel("SFT step")
    c.set_ylabel("Train loss (nats) ↓")
    c.set_title("Instruction tuning")
    c.legend(loc="center right", handlelength=1.6)
    fig.text(0.5, 0.0, "Moving averages of logged batches. NCM losses are per code and AR losses per token, "
             "so panels (a) and (b) are not comparable.", ha="center", fontsize=6.5, color=LABEL)
    save(fig, "training_curves")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    style()
    numbers = {}
    for make in (fig_schedules, fig_tokenizer_ablations, fig_lr_sweep, fig_generator_ablations, fig_canvas_mix, fig_training):
        make(numbers)
    (OUT / "numbers.json").write_text(json.dumps(numbers, indent=1))
    print(f"wrote {len(list(OUT.glob('*.pdf')))} figures to {OUT}/")


if __name__ == "__main__":
    main()
