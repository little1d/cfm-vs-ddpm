from pathlib import Path
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import matplotlib.pyplot as plt
import pandas as pd


RESULT_DIRS = {1000: Path("outputs_steps1000"), 5000: Path("outputs_steps5000")}
DATASETS = ["two_moons", "eight_gaussians"]
METHODS = ["ddpm", "ot_cfm"]
COLORS = {"ddpm": "#1f77b4", "ot_cfm": "#d62728"}
LABELS = {"ddpm": "DDPM", "ot_cfm": "OT-CFM"}
DATASET_LABELS = {"two_moons": "Two Moons", "eight_gaussians": "Eight Gaussians"}


def load_results():
    frames = []
    for steps, out_dir in RESULT_DIRS.items():
        path = out_dir / "results.csv"
        df = pd.read_csv(path)
        df["training_steps"] = steps
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def plot_metric_comparison(metric, ylabel, out_path):
    df = load_results()
    summary = (
        df.groupby(["training_steps", "dataset", "n_train", "method"])
        .agg(metric_mean=(metric, "mean"), metric_std=(metric, "std"))
        .reset_index()
    )

    fig, axes = plt.subplots(
        len(DATASETS),
        len(RESULT_DIRS),
        figsize=(10, 6),
        sharey=False,
        constrained_layout=True,
    )

    for row, dataset in enumerate(DATASETS):
        for col, steps in enumerate(sorted(RESULT_DIRS)):
            ax = axes[row, col]
            sub = summary[
                (summary["dataset"] == dataset)
                & (summary["training_steps"] == steps)
            ]
            for method in METHODS:
                m = sub[sub["method"] == method].sort_values("n_train")
                ax.errorbar(
                    m["n_train"],
                    m["metric_mean"],
                    yerr=m["metric_std"].fillna(0.0),
                    marker="o",
                    linewidth=2,
                    capsize=3,
                    color=COLORS[method],
                    label=LABELS[method],
                )
            ax.set_title(f"{DATASET_LABELS[dataset]} | {steps} training steps")
            ax.set_xlabel("Training set size (n_train)")
            ax.set_ylabel(ylabel)
            ax.set_xticks(sorted(sub["n_train"].unique()))
            ax.grid(True, alpha=0.25)
            ax.legend(title="Method", frameon=False, loc="best")

    fig.suptitle(f"DDPM vs OT-CFM: {ylabel} across training steps and n_train", fontsize=14)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(out_path)


if __name__ == "__main__":
    plot_metric_comparison("mmd", "MMD (lower is better)", Path("step_comparison_mmd.png"))
    plot_metric_comparison(
        "coverage", "Coverage (higher is better)", Path("step_comparison_coverage.png")
    )
