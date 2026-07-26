"""Plot forward-latency benchmarks recorded by scripts/bench_forward_latency.py.

Reads the CSV, draws one line per (model, mode) — color identifies the model,
solid = compiled, dashed = eager — and saves the figure next to the CSV.

Examples:
    python scripts/plot_forward_latency.py
    python scripts/plot_forward_latency.py --models 0.5B 3B
"""

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Colorblind-safe palette (Okabe–Ito); model colors stay stable as series are added.
MODEL_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
LINESTYLES = {"eager": (0, (4, 2)), "compiled": "-"}


def load_rows(path, models_filter):
    """Read the CSV; if a (model, mode, batch) combination repeats, the last
    row wins, so re-running a benchmark simply overrides old numbers."""
    df = pd.read_csv(path)
    if models_filter:
        df = df[df["model"].isin(models_filter)]
    return df.drop_duplicates(subset=["model", "mode", "batch_size"], keep="last")


def main() -> None:
    df = load_rows(args.input, args.models)
    if df.empty:
        raise SystemExit(f"no matching rows in {args.input}")

    # CSV order fixes each model's color slot.
    models = list(dict.fromkeys(df["model"]))

    fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=300)

    for (model, mode), group in sorted(df.groupby(["model", "mode"])):
        group = group.sort_values("batch_size")
        color = MODEL_COLORS[models.index(model) % len(MODEL_COLORS)]
        ax.plot(
            group["batch_size"],
            group["latency_ms"],
            lw=1.8,
            marker="o",
            ms=4,
            color=color,
            ls=LINESTYLES[mode],
            label=f"{model} {mode}",
        )

    all_batches = sorted(df["batch_size"].unique())
    ax.set_xscale("log", base=2)
    ax.set_xticks(all_batches)
    ax.set_xticklabels([str(b) for b in all_batches])
    ax.set_xlim(all_batches[0], all_batches[-1])
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Batch size")
    ax.set_ylabel("Forward-pass latency (ms)")

    ax.grid(axis="y", color="#D9D9D9", lw=0.7)
    ax.tick_params(labelsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#B3B3B3")
    ax.legend(loc="upper left", frameon=False, fontsize=9, ncol=2)

    fig.tight_layout()
    fig.savefig(args.output, facecolor="white", bbox_inches="tight")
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
    args = parser.parse_args()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    main()
