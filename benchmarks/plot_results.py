"""Plot benchmark results from load_test CSV files.

Produces latency-vs-concurrency and tier-distribution figures and saves
them as PNGs in the results/ directory alongside the source CSVs.
"""

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

logger = logging.getLogger(__name__)


def load_csv(csv_path: str) -> pd.DataFrame:
    """Load a benchmark CSV produced by load_test.py.

    Args:
        csv_path: Path to the CSV file.

    Returns:
        DataFrame with columns: concurrency, latency_ms, tier_used,
        tokens_generated, success.
    """
    df = pd.read_csv(csv_path)
    df = df[df["success"].astype(bool)]  # drop failed requests
    return df


def plot_latency_vs_concurrency(df: pd.DataFrame, output_path: Path) -> None:
    """Plot median and p99 latency against concurrency level.

    Args:
        df: Benchmark DataFrame (successful requests only).
        output_path: Path to write the PNG.
    """
    grouped = df.groupby("concurrency")["latency_ms"].agg(
        median="median", p99=lambda x: x.quantile(0.99)
    ).reset_index()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(grouped["concurrency"], grouped["median"], marker="o", label="Median")
    ax.plot(grouped["concurrency"], grouped["p99"], marker="s", linestyle="--", label="p99")
    ax.set_xlabel("Concurrency (simultaneous requests)")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("EdgeServe: Latency vs Concurrency")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved %s", output_path)


def plot_tier_distribution(df: pd.DataFrame, output_path: Path) -> None:
    """Plot the fraction of requests routed to edge vs cloud per concurrency level.

    Args:
        df: Benchmark DataFrame (successful requests only).
        output_path: Path to write the PNG.
    """
    counts = df.groupby(["concurrency", "tier_used"]).size().unstack(fill_value=0)
    fractions = counts.div(counts.sum(axis=1), axis=0)

    fig, ax = plt.subplots(figsize=(8, 5))
    fractions.plot(kind="bar", stacked=True, ax=ax, colormap="Set2")
    ax.set_xlabel("Concurrency")
    ax.set_ylabel("Fraction of requests")
    ax.set_title("EdgeServe: Tier Distribution vs Concurrency")
    ax.legend(title="Tier")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved %s", output_path)


def generate_plots(csv_path: str) -> None:
    """Load a benchmark CSV and generate all plots.

    Args:
        csv_path: Path to the load_test CSV file.
    """
    df = load_csv(csv_path)
    base = Path(csv_path).stem
    out_dir = Path(csv_path).parent

    plot_latency_vs_concurrency(df, out_dir / f"{base}_latency.png")
    plot_tier_distribution(df, out_dir / f"{base}_tier_dist.png")


if __name__ == "__main__":
    # Usage: python -m benchmarks.plot_results results/load_test_<ts>.csv
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Plot EdgeServe benchmark results.")
    parser.add_argument("csv", help="Path to benchmark CSV file.")
    args = parser.parse_args()
    generate_plots(args.csv)
