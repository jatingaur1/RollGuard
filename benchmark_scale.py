"""
benchmark_scale.py
Benchmark RollGuard data generation and deduplication across configurable voter scales.
Takes sizes from command line (default 12000 and 50000).
Saves a chart (benchmark_results.png) and prints timing and comparison reduction per size.
"""
import argparse
import time
import os
from rollguard import data_generator, deduplication_engine


def main():
    parser = argparse.ArgumentParser(description="RollGuard Scale Benchmarking")
    parser.add_argument(
        "--scales",
        nargs="+",
        type=int,
        default=[12000, 50000],
        help="List of voter dataset sizes to benchmark (default: 12000 50000)"
    )
    args = parser.parse_args()
    scales = args.scales
    results = []

    print("=" * 90)
    print("                     RollGuard Scale Benchmarking")
    print("=" * 90)
    header = (f"{'Scale':<10} | {'Gen Time (s)':<14} | {'Dedup Time (s)':<15} | "
              f"{'Pairs Compared':<18} | {'Brute Force':<18} | {'Reduction %':<12}")
    print(header)
    print("-" * len(header))

    for scale in scales:
        n_duplicates = max(1, int(scale * 350 / 12000))

        # Time data generation
        t0 = time.time()
        df, gt_df = data_generator.generate_data(
            n_voters=scale, n_duplicates=n_duplicates, seed=42
        )
        gen_time = time.time() - t0

        # Time deduplication
        t1 = time.time()
        dedup_results, stats = deduplication_engine.run_dedup(df)
        dedup_time = time.time() - t1

        row = {
            "scale": scale,
            "gen_time": gen_time,
            "dedup_time": dedup_time,
            "comparisons": stats["comparisons_made"],
            "brute_force": stats["brute_force_comparisons"],
            "reduction_pct": stats["percentage_avoided"],
        }
        results.append(row)

        print(f"{scale:<10} | {gen_time:<14.2f} | {dedup_time:<15.2f} | "
              f"{stats['comparisons_made']:<18,} | {stats['brute_force_comparisons']:<18,} | "
              f"{stats['percentage_avoided']:<12.3f}%")

    # ── Save chart ───────────────────────────────────────────────
    chart_path = os.path.abspath("benchmark_results.png")
    try:
        import matplotlib
        matplotlib.use("Agg")   # non-interactive backend
        import matplotlib.pyplot as plt

        scales_labels = [f"{s // 1000}K" if s >= 1000 else str(s) for s in [r["scale"] for r in results]]
        gen_times = [r["gen_time"] for r in results]
        dedup_times = [r["dedup_time"] for r in results]
        reductions = [r["reduction_pct"] for r in results]

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        fig.suptitle("RollGuard Scale Benchmark", fontsize=14)

        # Plot 1: generation time
        axes[0].bar(scales_labels, gen_times, color="steelblue", width=0.4)
        axes[0].set_title("Data Generation Time")
        axes[0].set_xlabel("Voters")
        axes[0].set_ylabel("Time (seconds)")
        for i, v in enumerate(gen_times):
            axes[0].text(i, v + 0.05, f"{v:.2f}s", ha="center")

        # Plot 2: dedup runtime
        axes[1].bar(scales_labels, dedup_times, color="darkorange", width=0.4)
        axes[1].set_title("Deduplication Runtime")
        axes[1].set_xlabel("Voters")
        axes[1].set_ylabel("Time (seconds)")
        for i, v in enumerate(dedup_times):
            axes[1].text(i, v + 0.05, f"{v:.2f}s", ha="center")

        # Plot 3: comparison reduction ratio
        axes[2].bar(scales_labels, reductions, color="seagreen", width=0.4)
        axes[2].set_title("Comparison Reduction Ratio")
        axes[2].set_xlabel("Voters")
        axes[2].set_ylabel("Reduction (%)")
        axes[2].set_ylim(99.0, 100.0)
        for i, v in enumerate(reductions):
            axes[2].text(i, v - 0.1, f"{v:.3f}%", ha="center", color="white", fontweight="bold")

        plt.tight_layout()
        plt.savefig(chart_path, dpi=150)
        print(f"\nSaved benchmark chart to: {chart_path}")
    except ImportError:
        print("\nmatplotlib not installed — skipping chart generation.")

    return chart_path


if __name__ == "__main__":
    main()
