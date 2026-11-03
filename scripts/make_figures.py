"""Paper figures from the first B300 node run (runs/ is gitignored, so every plotted number
is also written to figures/numbers.json).

    uv run --group figures python scripts/make_figures.py
"""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

RUNS = Path("runs")
OUT = Path("figures")

# Reference palette (dataviz skill), validated for 3 series all-pairs and 8 adjacent on a
# light surface. Aqua sits under 3:1 contrast, so every chart using it is direct-labeled.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
SERIES = (BLUE, ORANGE, AQUA, YELLOW, MAGENTA)
INK, INK_2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"

SEEDED_SCHEDULES = ("1-2-8-32", "1-8-16-32", "1-2-4-8-16-32")
EXTRA_SCHEDULES = ("1-8-32", "1-16-32", "1-4-16-32", "1-4-8-16-32")


def style() -> None:
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "axes.titlelocation": "left", "axes.titleweight": "bold",
        "lines.linewidth": 2, "figure.dpi": 100, "savefig.dpi": 220, "savefig.bbox": "tight",
        "pdf.fonttype": 42,  # editable text in the PDF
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


def save(fig, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)


def fig_schedules(numbers: dict) -> None:
    rows = {}
    for name in SEEDED_SCHEDULES:
        rows[name] = [m["accuracy_by_levels"] for m in seeds("schedule", name)]
    for name in EXTRA_SCHEDULES:
        rows[name] = [m["accuracy_by_levels"] for m in seeds("schedule_more", name)]
    numbers["tokenizer_schedules"] = rows

    fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={"width_ratios": [1.05, 1]})
    order = sorted(rows, key=lambda n: np.mean([r[-1] for r in rows[n]]))
    for i, name in enumerate(order):
        finals = [r[-1] for r in rows[name]]
        coarse = int(name.split("-")[-2])  # positions per region just before full resolution
        color = BLUE if coarse == 8 else ORANGE
        left.scatter(finals, [i] * len(finals), s=22, color=color, edgecolor="white", linewidth=0.8, zorder=3)
        if len(finals) > 1:
            left.plot([np.mean(finals)] * 2, [i - 0.28, i + 0.28], color=INK, linewidth=1.2, zorder=4)
    left.set_yticks(range(len(order)), order)
    left.set_xlabel("full-depth reconstruction accuracy")
    left.set_title("a  Full-depth accuracy by schedule")
    left.grid(axis="x", color=GRID, linewidth=0.6)
    left.grid(axis="y", visible=False)
    left.scatter([], [], s=22, color=BLUE, label="last coarse level: 8 per region")
    left.scatter([], [], s=22, color=ORANGE, label="last coarse level: 16 per region")
    left.legend(loc="upper left", handletextpad=0.2)

    for name, color in zip(SEEDED_SCHEDULES, SERIES):
        levels = [int(p) for p in name.split("-")]
        mean = np.mean(rows[name], axis=0)
        right.plot(levels, mean, color=color, marker="o", markersize=4.5, markeredgecolor="white",
                   markeredgewidth=0.8, label=name)
    right.set_xscale("log", base=2)
    right.set_xticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"])
    right.set_xlim(0.8, 40)
    right.set_ylim(0, 0.85)
    right.set_xlabel("codes per 32-token region at that level")
    right.set_ylabel("reconstruction accuracy")
    right.set_title("b  Accuracy after each level (3-seed mean)")
    right.legend(loc="upper left")
    fig.text(0.01, -0.04, "Small-scale tokenizer. a: dots are seeds, bars the mean of 3 seeds (rows without a bar have one seed).",
             fontsize=7, color=MUTED)
    fig.tight_layout(w_pad=2.5)
    save(fig, "tokenizer_schedules")


def grouped(ax, groups: list[str], series: dict, colors, width=0.36) -> None:
    """Bars of the seed mean with each seed as a dot; series = {name: [[value per group] per seed]}."""
    offsets = (np.arange(len(series)) - (len(series) - 1) / 2) * (width + 0.04)
    for (name, per_seed), offset, color in zip(series.items(), offsets, colors):
        values = np.array(per_seed)
        x = np.arange(len(groups)) + offset
        ax.bar(x, values.mean(axis=0), width, color=color, label=name, zorder=2, edgecolor="white", linewidth=1)
        for row in values:
            ax.scatter(x, row, s=9, color=INK, zorder=3, linewidth=0)
    ax.set_xticks(range(len(groups)), groups)


def fig_tokenizer_ablations(numbers: dict) -> None:
    dropout = {v: [m["accuracy_by_levels"] for m in seeds("nested_dropout", v)] for v in ("50", "off")}
    depth = {v: [[m["accuracy_by_levels"][-1], m["coverage"][-1]] for m in seeds("decoder_depth", v)]
             for v in ("1-layer", "4-layers")}
    numbers["nested_dropout_accuracy_by_level"] = dropout
    numbers["decoder_depth_full_accuracy_and_coverage"] = depth

    fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1.4, 1]})
    grouped(left, ["1", "2", "8", "32 (full)"], {"nested dropout 50%": dropout["50"], "no nested dropout": dropout["off"]},
            (BLUE, ORANGE))
    left.set_xlabel("codes per 32-token region (schedule 1-2-8-32)")
    left.set_ylabel("reconstruction accuracy")
    left.set_ylim(0, 0.9)
    left.set_title("a  Nested dropout")
    left.legend(loc="upper left")

    grouped(right, ["full-depth\naccuracy", "full-depth\ncodebook use"],
            {"1-layer decoder": depth["1-layer"], "4-layer decoder": depth["4-layers"]}, (BLUE, ORANGE))
    right.set_ylim(0, 1.25)
    right.set_yticks(np.linspace(0, 1, 6))
    right.set_title("b  Decoder depth")
    right.legend(loc="upper left", ncol=2, columnspacing=1)
    fig.text(0.01, -0.04, "Bars: mean of 3 seeds; dots: individual seeds. Small-scale tokenizer.", fontsize=7, color=MUTED)
    fig.tight_layout(w_pad=2.5)
    save(fig, "tokenizer_ablations")


SWEEP = (("a_2k_5e-4", "2k steps, lr 5e-4"), ("d_4k_5e-4", "4k steps, lr 5e-4"), ("b_6k_3e-4", "6k steps, lr 3e-4"),
         ("c_6k_1.5e-4", "6k steps, lr 1.5e-4"), ("e_10k_1e-4", "10k steps, lr 1e-4"))


def fig_lr_sweep(numbers: dict) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={"width_ratios": [1.5, 1]})
    finals = {}
    for (run, label), color in zip(SWEEP, SERIES):
        train, evals = read_log(RUNS / "tok-sweep" / run / "log.jsonl")
        steps = [r["step"] for r in train]
        raw = [r["reconstruction"] for r in train]
        left.plot(steps, raw, color=color, linewidth=0.5, alpha=0.2)
        left.plot(steps, smooth(raw), color=color, linewidth=1.6, label=label)
        last = evals[-1]["eval"]
        finals[label] = {"full_depth_accuracy": last["accuracy_by_levels"][-1], "end_accuracy": last["end_accuracy"]}
    numbers["tokenizer_lr_sweep"] = finals
    left.set_ylim(3.5, 5.5)
    left.set_xlabel("training step")
    left.set_ylabel("reconstruction loss (nats)")
    left.set_title("a  Training curves (moving average)")
    left.legend(loc="upper left", bbox_to_anchor=(0, -0.28), ncol=2, columnspacing=1)

    labels = [label for _, label in SWEEP]
    y = np.arange(len(labels))
    right.scatter([finals[l]["full_depth_accuracy"] for l in labels], y, s=26, color=BLUE, zorder=3, label="full-depth accuracy")
    right.scatter([finals[l]["end_accuracy"] for l in labels], y, s=26, color=ORANGE, marker="D", zorder=3, label="end-of-answer accuracy")
    for i, l in enumerate(labels):
        right.plot([finals[l]["full_depth_accuracy"], finals[l]["end_accuracy"]], [i, i], color=GRID, linewidth=1, zorder=2)
    right.set_yticks(y, labels)
    right.invert_yaxis()
    right.set_xlim(0, 1)
    right.grid(axis="x", color=GRID, linewidth=0.6)
    right.grid(axis="y", visible=False)
    right.set_title("b  Final evaluation")
    right.legend(loc="upper left", bbox_to_anchor=(0, -0.28), handletextpad=0.2)
    fig.tight_layout(w_pad=2.5)
    save(fig, "tokenizer_lr_sweep")


GENERATOR_VARIANTS = (
    ("corruption", "flat-50", "flat 50% corruption"),
    ("corruption", "off", "no corruption *"),
    ("loss_weighting", "every-code", "loss per code, not per level"),
    ("region_sticker", "plus-region-sticker", "plus region sticker"),
    ("prompt_pretraining", "off", "no prompts in pretraining"),
)


def fig_generator_ablations(numbers: dict) -> None:
    base = seeds("corruption", "decreasing-65-50-35")[0]
    base_repeat = load(RUNS / "ablations-seed1" / "loss_weighting" / "every-level" / "metrics.json")
    noise = abs(base_repeat["level_accuracy"][-1] - base["level_accuracy"][-1])
    deltas = {}
    for ablation, variant, label in GENERATOR_VARIANTS:
        m = seeds(ablation, variant)[0]
        deltas[label] = {"fine_accuracy": m["level_accuracy"][-1] - base["level_accuracy"][-1],
                         "prompt_dependence": m["prompt_dependence"] - base["prompt_dependence"]}
    numbers["generator_ablations_vs_baseline"] = {"deltas": deltas, "baseline": base,
                                                  "seed_noise_fine_accuracy": noise}

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    labels = [label for *_, label in GENERATOR_VARIANTS]
    y = np.arange(len(labels))
    for ax, key, title, band in ((axes[0], "fine_accuracy", "a  Finest-level accuracy vs baseline", noise),
                                 (axes[1], "prompt_dependence", "b  Prompt dependence vs baseline", None)):
        values = [deltas[l][key] for l in labels]
        if band:
            ax.axvspan(-band, band, color=GRID, alpha=0.8, zorder=1, linewidth=0)
        ax.axvline(0, color=MUTED, linewidth=0.8, zorder=2)
        ax.barh(y, values, height=0.5, color=[BLUE if v >= 0 else ORANGE for v in values], zorder=3)
        for yi, v in zip(y, values):
            ax.annotate("0.000" if abs(v) < 5e-4 else f"{v:+.3f}", (v, yi), xytext=(4 if v >= 0 else -4, 0), textcoords="offset points",
                        ha="left" if v >= 0 else "right", va="center", fontsize=7, color=INK_2)
        ax.set_title(title)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.grid(axis="y", visible=False)
        lim = max(abs(v) for v in values) * 1.7
        ax.set_xlim(-lim, lim)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(5, symmetric=True))
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("change in accuracy")
    axes[1].set_xlabel("change in loss when the prompt is blanked (nats)")
    fig.text(0.01, -0.1, f"Small 8-layer generator, one seed. Gray band: seed-to-seed spread of the baseline ({noise:.3f}). "
             "* Teacher-forced eval never shows the model\nits own mistakes, which is what corruption trains for; "
             "this eval cannot measure its benefit.", fontsize=7, color=MUTED)
    fig.tight_layout(w_pad=2)
    save(fig, "generator_ablations")


def fig_canvas_mix(numbers: dict) -> None:
    mixes = ("60-25-15", "80-10-10", "40-35-25")
    keys = (("blank_accuracy", "BLANK (trim)"), ("more_accuracy", "MORE (too small)"), ("level0_within_1", "length within 1 region"))
    data = {mix: [[m[k] for k, _ in keys] for m in seeds("canvas_mix", mix)] for mix in mixes}
    numbers["canvas_mix"] = data

    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    names = {"60-25-15": "60/25/15 (current)", "80-10-10": "80/10/10", "40-35-25": "40/35/25"}
    grouped(ax, [label for _, label in keys], {names[m]: data[m] for m in mixes}, (BLUE, ORANGE, AQUA), width=0.26)
    ax.set_ylim(0, 1)
    ax.set_ylabel("accuracy")
    ax.set_title("SFT canvas mix (exact / too big / too small)")
    ax.legend(loc="upper right", ncol=1)
    fig.text(0.01, -0.09, "Small generator. Bars: mean of finished seeds (2 for 60/25/15, 1 otherwise); dots: seeds.\n"
             "The two 60/25/15 seeds differ by .15 on MORE and .19 on length, so single-seed gaps here are not yet reliable.",
             fontsize=7, color=MUTED)
    fig.tight_layout()
    save(fig, "canvas_mix")


def smooth(values: list[float], alpha: float = 0.15) -> np.ndarray:
    out, level = [], values[0]
    for v in values:
        level = alpha * v + (1 - alpha) * level
        out.append(level)
    return np.array(out)


def fig_training(numbers: dict) -> None:
    ncm_train, ncm_eval = read_log(RUNS / "ncm-pretrain" / "log.jsonl")
    ar_train, ar_eval = read_log(RUNS / "ar-pretrain" / "log.jsonl")
    numbers["ncm_pretrain_eval"] = ncm_eval
    numbers["ar_pretrain_eval"] = ar_eval

    fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 2.7))
    steps = [r["step"] for r in ncm_train]
    names = ("level 1 (1 code/region)", "level 2 (2)", "level 3 (8)", "level 4 (32, full)")
    for i, (name, color) in enumerate(zip(names, (BLUE, ORANGE, AQUA, MAGENTA))):
        raw = [r["levels"][i] for r in ncm_train]
        left.plot(steps, raw, color=color, linewidth=0.6, alpha=0.25)
        left.plot(steps, smooth(raw), color=color, linewidth=1.8, label=name)
    left.set_xlabel("step (393k-token batches)")
    left.set_ylabel("training loss (nats per code)")
    left.set_title("a  NCM generator pretraining, by level")
    left.legend(loc="lower left", ncol=2, columnspacing=1)
    left.set_ylim(2.5, 9)

    steps = [r["step"] * 131_072 / 1e9 for r in ar_train]
    raw = [r["loss"] for r in ar_train]
    right.plot(steps, raw, color=BLUE, linewidth=0.6, alpha=0.25)
    right.plot(steps, smooth(raw), color=BLUE, linewidth=1.8, label="train")
    right.plot([r["step"] * 131_072 / 1e9 for r in ar_eval], [r["eval"]["loss"] for r in ar_eval], color=ORANGE,
               marker="o", markersize=4.5, markeredgecolor="white", markeredgewidth=0.8, label="validation")
    right.set_xlabel("training tokens (billions)")
    right.set_ylabel("loss (nats per token)")
    right.set_title("b  AR baseline pretraining")
    right.legend(loc="upper right")
    right.set_ylim(1.5, 6)
    fig.text(0.01, -0.05, "Faint: logged batches; bold: exponential moving average. Losses are per code (NCM) and per "
             "token (AR), so the panels are not comparable.", fontsize=7, color=MUTED)
    fig.tight_layout(w_pad=2.5)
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
