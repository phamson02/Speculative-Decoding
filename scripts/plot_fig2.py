"""Plot the two panels of Figure 2 from scripts/bench_fig2_configs.py output.

(a) maximum acceptance length per decoding step against the best fixed window,
(b) draft forwards, target forwards and throughput for the fixed window and the
optimal per-step window, over the whole benchmark.

    python scripts/plot_fig2.py --steps-csv ... --summary-csv ... --output ...
"""

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Match the colorblind-safe palette used by plot_forward_latency.py.
FIXED, OPTIMAL = "#0072B2", "#D55E00"
GRID = "#D9D9D9"


def panel_a(ax, steps, gamma, num_steps, ymax):
    """Per-step maximum acceptance length, coloured against the fixed window."""
    trace = steps.head(num_steps).reset_index(drop=True)
    values = trace["accepted"].to_numpy()
    colors = [FIXED if value <= gamma else OPTIMAL for value in values]
    ax.bar(range(len(values)), values, width=0.82, color=colors, linewidth=0)

    ax.set_ylim(0, ymax or values.max() * 1.08)

    # Faint separators wherever the trace moves on to the next task.
    boundaries = trace.index[trace["task_id"] != trace["task_id"].shift()][1:]
    for boundary in boundaries:
        ax.axvline(boundary - 0.5, color="#E6E6E6", lw=0.7, zorder=0)

    ax.axhline(gamma, color="#666666", lw=1.1, ls=(0, (4, 3)), zorder=3)
    ax.annotate(
        f"Fixed $\\gamma$ = {gamma}",
        (len(values) * 0.99, gamma),
        xytext=(0, 4),
        textcoords="offset points",
        ha="right",
        fontsize=8.5,
        color="#555555",
        zorder=4,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
    )
    ax.set_xlim(-1, len(values))
    ax.set_xlabel("Decoding step")
    ax.set_ylabel("Maximum acceptance length")
    ax.set_title("(a)", fontsize=10.5, loc="left", pad=6, weight="bold")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=FIXED),
        plt.Rectangle((0, 0), 1, 1, color=OPTIMAL),
    ]
    ax.legend(
        handles,
        [
            f"Acceptance ≤ {gamma}",
            f"Acceptance > {gamma}",
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=2,
        frameon=False,
        fontsize=8.5,
        handlelength=1.1,
        handleheight=1.1,
        columnspacing=1.6,
    )


def panel_b(axes, metrics, gamma):
    """One independently scaled row per metric: fixed window vs optimal."""
    for ax, (label, fixed_value, optimal_value, fmt) in zip(axes, metrics):
        ax.barh(1, fixed_value, height=0.46, color=FIXED)
        ax.barh(0, optimal_value, height=0.46, color=OPTIMAL)
        span = max(fixed_value, optimal_value)
        for y, value in ((1, fixed_value), (0, optimal_value)):
            ax.annotate(
                fmt.format(value),
                (value, y),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=8.5,
            )
        ax.set_xlim(0, span * 1.25)
        ax.set_ylim(-0.6, 1.6)
        ax.set_title(label, fontsize=9.5, loc="left", pad=3)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=FIXED),
        plt.Rectangle((0, 0), 1, 1, color=OPTIMAL),
    ]
    axes[-1].legend(
        handles,
        [f"Fixed window $\\gamma$ = {gamma}", "Optimal window $\\gamma^\\star$"],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.2),
        ncol=2,
        frameon=False,
        fontsize=8.5,
        handlelength=1.1,
        handleheight=1.1,
        columnspacing=1.4,
    )


def main() -> None:
    steps = pd.read_csv(args.steps_csv)
    summary = pd.read_csv(args.summary_csv)
    oracle_steps = steps[steps["config"] == "oracle"]
    if args.task_id:
        oracle_steps = oracle_steps[oracle_steps["task_id"] == args.task_id]
    if oracle_steps.empty:
        raise SystemExit(f"no oracle steps in {args.steps_csv}")

    fixed = summary[summary["config"] == "fixed"]
    if args.gamma:
        fixed = fixed[fixed["gamma"] == args.gamma]
    gammas = fixed["gamma"].unique()
    if len(gammas) != 1:
        raise SystemExit(f"pass --gamma to pick one of {sorted(gammas)}")
    gamma = int(gammas[0])
    oracle = summary[summary["config"] == "oracle"]

    def totals(rows):
        return (
            rows["draft_forwards"].sum(),
            rows["target_forwards"].sum(),
            rows["num_tokens"].sum() / rows["decode_seconds"].sum(),
        )

    fixed_draft, fixed_target, fixed_tps = totals(fixed)
    oracle_draft, oracle_target, oracle_tps = totals(oracle)
    metrics = [
        ("Draft forwards", fixed_draft, oracle_draft, "{:,.0f}"),
        ("Target forwards", fixed_target, oracle_target, "{:,.0f}"),
        ("Throughput (tokens/s)", fixed_tps, oracle_tps, "{:,.1f}"),
    ]

    fig = plt.figure(figsize=(10.5, 3.8), dpi=300)
    outer = fig.add_gridspec(1, 2, width_ratios=[1.55, 1], wspace=0.24)
    ax_a = fig.add_subplot(outer[0])
    inner = outer[1].subgridspec(3, 1, hspace=0.62)
    axes_b = [fig.add_subplot(inner[row]) for row in range(3)]

    panel_a(ax_a, oracle_steps, gamma, args.num_steps, args.ymax)
    ax_a.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    ax_a.set_axisbelow(True)
    ax_a.tick_params(labelsize=8.5)
    for side in ("top", "right"):
        ax_a.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax_a.spines[side].set_color("#B3B3B3")

    panel_b(axes_b, metrics, gamma)
    top = axes_b[0].get_position()
    fig.text(
        top.x0,
        0.97,
        "(b)",
        fontsize=10.5,
        va="top",
        weight="bold",
    )

    for path in args.output:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, facecolor="white", bbox_inches="tight")
        print("saved", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--steps-csv", default="benchmarks/fig2_humaneval/fig2_steps.csv"
    )
    parser.add_argument(
        "--summary-csv", default="benchmarks/fig2_humaneval/fig2_configs.csv"
    )
    parser.add_argument(
        "--output", nargs="+", default=["benchmarks/fig2_humaneval/fig2.png"]
    )
    parser.add_argument(
        "--gamma", type=int, default=None, help="Fixed window to compare against."
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=150,
        help="Steps shown in panel (a), concatenated across tasks in order.",
    )
    parser.add_argument(
        "--task-id", default=None, help="Restrict panel (a) to one HumanEval task."
    )
    parser.add_argument(
        "--ymax",
        type=float,
        default=None,
        help="Clip panel (a) at this y-axis value.",
    )
    args = parser.parse_args()
    main()
