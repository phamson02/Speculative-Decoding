"""Aggregate branch traces and plot cumulative acceptance by draft position."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def aggregate_rates(branches: pd.DataFrame, max_gamma: int) -> pd.DataFrame:
    rows = []
    for position in range(1, max_gamma + 1):
        observed = int((branches["observed_length"] >= position).sum())
        accepted = int((branches["accepted_length"] >= position).sum())
        rows.append(
            {
                "draft_position": position,
                "branches_observed": observed,
                "branches_accepted": accepted,
                "acceptance_rate": accepted / observed if observed else np.nan,
            }
        )
    return pd.DataFrame(rows)


def plot_rates(rates: pd.DataFrame, outputs: list[Path]) -> None:
    fig, ax = plt.subplots(figsize=(5.4, 3.4), dpi=300)
    ax.plot(
        rates["draft_position"],
        rates["acceptance_rate"],
        color="#0072B2",
        linewidth=2,
    )
    max_position = int(rates["draft_position"].max())
    ax.set_xlim(1, max_position)
    ax.set_ylim(0, 0.85)
    ax.set_xticks(sorted({1, max_position, *range(10, max_position + 1, 10)}))
    ax.set_xlabel("Draft position")
    ax.set_ylabel("Cumulative acceptance rate")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#B3B3B3")

    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, facecolor="white", bbox_inches="tight")
        print("saved", path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("benchmarks/acceptance_by_position/acceptance_branches.csv"),
    )
    parser.add_argument("--max-gamma", type=int, default=50)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmarks/acceptance_by_position"),
    )
    args = parser.parse_args()

    branches = pd.read_csv(args.input)
    rates = aggregate_rates(branches, args.max_gamma)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rates_path = args.output_dir / "acceptance_by_position.csv"
    rates.to_csv(rates_path, index=False)
    print("saved", rates_path)
    plot_rates(
        rates,
        [
            args.output_dir / "acceptance_by_position.png",
            args.output_dir / "acceptance_by_position.pdf",
        ],
    )


if __name__ == "__main__":
    main()
