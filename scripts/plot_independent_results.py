"""Render paper figures from completed aggregate evaluation outputs only."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Custodian's completed run folder")
    args = parser.parse_args()
    folder = args.results
    run = json.loads((folder / "evaluation_run.json").read_text(encoding="utf-8"))
    metrics = json.loads((folder / "final_test_metrics.json").read_text(encoding="utf-8"))
    classes = pd.read_csv(folder / "final_classification_report.csv").set_index("class")
    confusion = pd.read_csv(folder / "final_confusion_matrix.csv", index_col="actual")
    sheets = pd.read_csv(folder / "sheet_level_results.csv").sort_values(["class", "sheet_id"])
    matrix = confusion.loc[classes.index, classes.index].to_numpy()
    counts = matrix.sum(axis=1)
    precision = np.diag(matrix) / matrix.sum(axis=0)
    recall = np.diag(matrix) / counts
    f1 = 2 * np.diag(matrix) / (counts + matrix.sum(axis=0))
    if (
        any(run[key] != metrics[key] for key in ("model_sha256", "selected_pipeline_sha256"))
        or matrix.sum() != run["test_samples"] or len(sheets) != run["test_sheets"]
        or not sheets.sheet_id.is_unique or sheets.scans.sum() != matrix.sum()
        or sheets.correct_scans.sum() != np.trace(matrix)
        or not np.array_equal(counts, classes.support)
        or not np.allclose(classes[["precision", "recall", "f1-score"]], np.column_stack([precision, recall, f1]))
        or not np.isclose(f1.mean(), metrics["macro_f1"])
        or not np.isclose(np.trace(matrix) / matrix.sum(), metrics["accuracy"])
        or not np.allclose(sheets.correct_scans / sheets.scans, sheets.scan_accuracy)
        or not np.isclose(sheets.scan_accuracy.mean(), metrics["mean_sheet_accuracy"])
    ):
        raise ValueError("Completed run aggregates disagree")

    out = Path(__file__).resolve().parents[1] / "images" / "figures"
    labels = ["Black matte", "Cardboard", "Colored craft", "Glossy", "White printing"]
    blue, teal, gold = "#215A84", "#2D8077", "#BA6B24"
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#152437"})

    def save(fig, name):
        for ext in ("pdf", "png"):
            fig.savefig(out / f"08_{name}.{ext}", dpi=300, facecolor="white")
        plt.close(fig)

    def percent_axis(ax, right=1.02):
        ax.set_xlim(0, right)
        ax.set_xticks(np.linspace(0, 1, 5))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DBE4EB", linewidth=0.6)
        ax.tick_params(length=2)

    fig, ax = plt.subplots(figsize=(3.45, 2.95), layout="constrained")
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("paper_blue", ["#F4F8FB", blue])
    ax.imshow(matrix, cmap=cmap, vmin=0, vmax=matrix.max())
    ax.set_xticks(range(5), ["BM", "CB", "CC", "GL", "WP"])
    ax.set_yticks(range(5), labels)
    ax.set(xlabel="Predicted class", ylabel="Actual class")
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(6) - 0.5, minor=True)
    ax.set_yticks(np.arange(6) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=0.75)
    ax.tick_params(which="minor", length=0)
    for (row, col), n in np.ndenumerate(matrix):
        color = "white" if n >= 12 else "#192D40"
        ax.text(col, row, str(n), color=color, ha="center", va="center",
                fontweight="bold" if row == col else "normal")
    save(fig, "independent_confusion_matrix")

    fig, ax = plt.subplots(figsize=(3.45, 2.55), layout="constrained")
    y = np.arange(5)
    for offset, key, color in [(-1, "precision", blue), (0, "recall", gold), (1, "f1-score", teal)]:
        ax.barh(y + offset * .2, classes[key], height=.18, color=color,
                label="F1" if key == "f1-score" else key.title())
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    percent_axis(ax)
    ax.set_xlabel("Independent score")
    ax.legend(ncols=3, frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.01))
    save(fig, "independent_per_class")

    fig, ax = plt.subplots(figsize=(3.45, 3.2), layout="constrained")
    y = np.arange(len(sheets))
    colors = [gold if kind == "glossy paper" else blue for kind in sheets["class"]]
    ax.hlines(y, 0, sheets.scan_accuracy, colors=colors, linewidth=1.2, alpha=.55)
    ax.scatter(sheets.scan_accuracy, y, c=colors, s=15, zorder=3)
    ax.axvline(metrics["mean_sheet_accuracy"], linestyle="--", color="#5A6771", linewidth=.9)
    for i, row in enumerate(sheets.itertuples()):
        ax.text(row.scan_accuracy + .035, i, f"{row.correct_scans}/{row.scans}", va="center", fontsize=7)
    ax.set_yticks(y, sheets.sheet_id.str.removeprefix("TEST-"))
    ax.invert_yaxis()
    percent_axis(ax, right=1.22)
    ax.set_xlabel("Accuracy within each sheet")
    save(fig, "independent_per_sheet")

    fig, ax = plt.subplots(figsize=(3.45, 1.9), layout="constrained")
    keys = ("accuracy", "macro_f1")
    dev = [metrics["development_validation"][f"mean_{key}"] for key in keys]
    test = [metrics[key] for key in keys]
    for shift, values, color, label in [(-.16, dev, "#9EB2C3", "Development folds"),
                                         (.16, test, blue, "Independent test")]:
        pos = np.arange(2) + shift
        ax.barh(pos, values, height=.28, color=color, label=label)
        for y, v in zip(pos, values):
            ax.text(v + .018, y, f"{v:.2%}", va="center", fontsize=7)
    ax.set_yticks(range(2), ["Accuracy", "Macro F1"])
    ax.invert_yaxis()
    percent_axis(ax)
    ax.legend(ncols=2, frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.01))
    save(fig, "development_vs_independent")


if __name__ == "__main__":
    main()
