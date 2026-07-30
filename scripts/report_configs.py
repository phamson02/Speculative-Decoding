"""Render the configuration comparison table from scripts/bench_configs.py.

Aggregates the per-prompt rows into one row per configuration and writes a
markdown table: throughput, speedup over autoregressive decoding, acceptance
length, forward-pass counts and peak GPU memory.

    python scripts/report_configs.py --summary-csv ... --output table.md
"""

import argparse
from pathlib import Path

import pandas as pd

CONFIG_ORDER = ["ar", "fixed", "pacer", "oracle", "oracle-charged"]
LABELS = {
    "ar": "Autoregressive (target only)",
    "fixed": "Fixed window γ = {gamma}",
    "pacer": "PACER-lite (real verifier)",
    "oracle": "Oracle windows (free)",
    "oracle-charged": "Oracle windows (verifier charged)",
}


def aggregate(rows: pd.DataFrame) -> dict:
    tokens = rows["num_tokens"].sum()
    seconds = rows["decode_seconds"].sum()
    steps = rows["steps"].sum()
    gammas = rows["gamma"].dropna().unique()
    return {
        "config": rows["config"].iloc[0],
        "gamma": int(gammas[0]) if len(gammas) else None,
        "prompts": len(rows),
        "tokens": tokens,
        "seconds": seconds,
        "tokens_per_second": tokens / seconds,
        # Tokens committed per target verification, the acceptance length; the
        # autoregressive baseline commits exactly one and drafts nothing.
        "acceptance_length": (tokens - steps) / steps,
        "draft_forwards": rows["draft_forwards"].sum(),
        "target_forwards": rows["target_forwards"].sum(),
        "verifier_forwards": rows["verifier_forwards"].sum(),
        "peak_alloc_mib": rows["peak_alloc_mib"].max(),
    }


def main() -> None:
    df = pd.read_csv(args.summary_csv)
    present = [config for config in CONFIG_ORDER if config in set(df["config"])]
    totals = {config: aggregate(df[df["config"] == config]) for config in present}
    if "ar" not in totals:
        raise SystemExit("no autoregressive rows: speedup has no baseline")
    baseline = totals["ar"]["tokens_per_second"]

    lines = [
        (
            "| Configuration | Tokens/s | Speedup | Accept. length | Draft fwd | "
            "Target fwd | Verifier fwd | Peak MiB |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for config in present:
        row = totals[config]
        label = LABELS[config].format(gamma=row["gamma"])
        accept = "—" if config == "ar" else f"{row['acceptance_length']:.2f}"
        lines.append(
            f"| {label} | {row['tokens_per_second']:.1f} | "
            f"{row['tokens_per_second'] / baseline:.2f}× | {accept} | "
            f"{row['draft_forwards']:,} | {row['target_forwards']:,} | "
            f"{row['verifier_forwards']:,} | {row['peak_alloc_mib']:,.0f} |"
        )

    if {"oracle", "oracle-charged"} <= set(totals):
        free = totals["oracle"]["tokens_per_second"]
        charged = totals["oracle-charged"]["tokens_per_second"]
        lines += [
            "",
            (
                f"Verifier overhead (charged vs free oracle, identical decisions): "
                f"{free - charged:.1f} tok/s, "
                f"{(free - charged) / free:.1%} of free-oracle throughput."
            ),
        ]
        if "pacer" in totals:
            pacer = totals["pacer"]["tokens_per_second"]
            gap = free - pacer
            lines.append(
                f"PACER-lite trails the free oracle by {gap:.1f} tok/s: "
                f"{(free - charged) / gap:.0%} of that gap is verifier compute, "
                f"{(charged - pacer) / gap:.0%} is its window decisions."
            )

    table = "\n".join(lines) + "\n"
    print(table)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(table)
        print("saved", args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary-csv", default="benchmarks/configs_humaneval/configs.csv"
    )
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    main()
