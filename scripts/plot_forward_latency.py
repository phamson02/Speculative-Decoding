"""Plot forward-latency benchmarks recorded by scripts/bench_forward.py.

Reads the CSV, draws one line per (model, mode) — color identifies the model,
solid = compiled, dashed = eager — and saves a PNG next to the CSV.

Examples:
    python scripts/plot_forward.py
    python scripts/plot_forward.py --models 0.5B 3B --output benchmarks/small_vs_big.png
"""

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, TEXT, TEXT_SOFT, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e8e7e3"
# Keep model colors stable as new series are appended.
MODEL_COLORS = ["#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7", "#e34948"]
LINESTYLES = {"eager": (0, (4, 2)), "compiled": "-"}


def load_rows(path, models_filter):
    """Read the CSV; if a (model, mode, batch) combination repeats, the last
    row wins, so re-running a benchmark simply overrides old numbers."""
    df = pd.read_csv(path)
    if models_filter:
        df = df[df["model"].isin(models_filter)]
    return df.drop_duplicates(subset=["model", "mode", "batch_size"], keep="last")


def spread_labels(values, min_gap):
    """Nudge label y-positions apart so end-of-line labels never overlap.
    Returns adjusted positions in the same order as the input."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    adjusted = [values[i] for i in order]
    for k in range(1, len(adjusted)):
        adjusted[k] = max(adjusted[k], adjusted[k - 1] + min_gap)
    out = [0.0] * len(values)
    for k, i in enumerate(order):
        out[i] = adjusted[k]
    return out


def main() -> None:
    df = load_rows(args.input, args.models)
    if df.empty:
        raise SystemExit(f"no matching rows in {args.input}")

    # CSV order fixes each model's color slot.
    models = list(dict.fromkeys(df["model"]))

    fig, ax = plt.subplots(figsize=(9.2, 5.4), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    ends = []
    for (model, mode), group in sorted(df.groupby(["model", "mode"])):
        group = group.sort_values("batch_size")
        color = MODEL_COLORS[models.index(model) % len(MODEL_COLORS)]
        label = f"{model} {mode}"
        ax.plot(
            group["batch_size"],
            group["latency_ms"],
            lw=2,
            marker="o",
            ms=5.5,
            color=color,
            ls=LINESTYLES[mode],
            label=label,
        )
        ends.append((group["batch_size"].iloc[-1], group["latency_ms"].iloc[-1], label))

    min_gap = 0.04 * df["latency_ms"].max()
    label_ys = spread_labels([y for (_, y, _) in ends], min_gap)
    for (x, _, label), y in zip(ends, label_ys):
        ax.annotate(
            label,
            (x, y),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9.5,
            color=TEXT_SOFT,
        )

    all_batches = sorted(df["batch_size"].unique())
    ax.set_xscale("log", base=2)
    ax.set_xticks(all_batches)
    ax.set_xticklabels([str(b) for b in all_batches])
    # Leave horizontal space for direct labels.
    ax.set_xlim(all_batches[0] * 0.9, all_batches[-1] * 2.3)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Batch size", color=TEXT_SOFT, fontsize=10.5)
    ax.set_ylabel("Forward-pass latency (ms)", color=TEXT_SOFT, fontsize=10.5)
    ax.set_title(
        args.title, color=TEXT, fontsize=12.5, loc="left", pad=6, weight="bold"
    )

    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.tick_params(colors=TEXT_SOFT, labelsize=9.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.legend(loc="upper left", frameon=False, fontsize=9.5, labelcolor=TEXT_SOFT)

    fig.tight_layout()
    fig.savefig(args.output, facecolor=SURFACE, bbox_inches="tight")
    print("saved", args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=str, default="benchmarks/forward_times.csv")
    parser.add_argument("--output", type=str, default="benchmarks/forward_times.png")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Only plot these model labels (default: all in the CSV).",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Single-token decode latency: eager vs torch.compile",
    )

    args = parser.parse_args()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    main()
