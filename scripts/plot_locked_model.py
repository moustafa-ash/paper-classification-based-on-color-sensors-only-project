"""Visualize the frozen C03-T03 model using its development partition."""

from hashlib import sha256
from shutil import copyfile

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from sklearn.tree import plot_tree

from scripts.development_data import CHANNELS, ROOT, load_development
from scripts.preprocessing import select_features

MODEL_SHA256 = "29706c210d5269ef7b2f087d48afcb491bd6de28a944864d5bd8babc3651d046"
COLORS = ["#454650", "#BC884D", "#408A85", "#9979AB", "#E0D9C4"]


def save(fig, name):
    output = ROOT / "images" / "figures"
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{name}.{extension}", dpi=300, facecolor="white")
    copyfile(output / f"{name}.png", ROOT / "website" / "static" / f"{name}.png")
    plt.close(fig)


def main():
    path = ROOT / "models" / "jana_selected_pipeline.joblib"
    if sha256(path.read_bytes()).hexdigest() != MODEL_SHA256:
        raise ValueError("Expected the locked C03-T03 model")
    pipeline = joblib.load(path)
    forest = pipeline.named_steps["classifier"]
    scans, _ = load_development()
    features = select_features(scans[CHANNELS], feature_set="combined")
    classes = list(forest.classes_)
    labels = ["Black matte", "Cardboard", "Colored craft", "Glossy", "White printing"]
    assert list(forest.classes_) == [
        "black matte paper", "cardboard", "colored craft paper", "glossy paper",
        "white printing paper",
    ]

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#252953", "text.color": "#252953",
    })

    # Each panel holds the third model input at an observed development quantile.
    clear = np.linspace(features.clear_hz.min(), features.clear_hz.max(), 260)
    red = np.linspace(features.red_proportion.min(), features.red_proportion.max(), 220)
    x, y = np.meshgrid(clear, red)
    fig, axes = plt.subplots(1, 3, figsize=(13.3, 4.9), sharey=True)
    fig.suptitle("C03-T03 decision regions", fontsize=19, fontweight="bold", y=.98)
    for ax, quantile in zip(axes, (.25, .5, .75), strict=True):
        green = features.green_proportion.quantile(quantile)
        # The RGB sum is set to clear for synthetic grid points. Their proportions
        # and clear frequency uniquely determine all three inputs to this model.
        valid = (y + green) < 1
        raw = pd.DataFrame({
            "red_hz": (x * y)[valid],
            "green_hz": (x * green)[valid],
            "blue_hz": (x * (1 - y - green))[valid],
            "clear_hz": x[valid],
        })
        indices = pd.Categorical(pipeline.predict(raw), categories=classes).codes
        assert (indices >= 0).all()
        regions = np.full(x.shape, np.nan)
        regions[valid] = indices
        ax.pcolormesh(x, y * 100, regions, cmap=ListedColormap(COLORS),
                      vmin=-.5, vmax=4.5, shading="auto", rasterized=True)
        ax.set_title(f"Green proportion = {green * 100:.2f}%\nDevelopment P{int(quantile * 100)}")
        ax.set_xlabel("Clear frequency (Hz)")
        ax.set_xlim(clear[0], clear[-1])
    axes[0].set_ylabel("Red proportion (%)")
    for ax in axes:
        ax.set_xticks([1000, 4000, 7000, 10000])
    fig.legend([Patch(facecolor=color, edgecolor="#454650") for color in COLORS],
               labels, loc="lower center", bbox_to_anchor=(.5, .095), ncols=5,
               frameon=False)
    fig.text(.5, .045, "Synthetic grid using observed feature ranges; regions may include combinations absent from development scans.",
             ha="center", fontsize=9)
    fig.subplots_adjust(left=.08, right=.98, top=.77, bottom=.28, wspace=.13)
    save(fig, "09_selected_model_decision_regions")

    # Show the distribution of actual forest structure and feature importance.
    estimators = forest.estimators_
    depths = np.array([tree.get_depth() for tree in estimators])
    roots = np.array([tree.tree_.feature[0] for tree in estimators])
    feature_names = ["Clear frequency", "Red proportion", "Green proportion"]
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.8))
    fig.suptitle(f"Inside C03-T03 | {len(estimators)} decision trees",
                 fontsize=19, fontweight="bold", y=.98)
    values, counts = np.unique(depths, return_counts=True)
    axes[0].bar_label(axes[0].bar(values, counts, color="#626FAD"), padding=3)
    axes[0].set_ylim(0, counts.max() * 1.12)
    axes[0].set(xticks=values, xlabel="Tree depth", ylabel="Number of trees",
                title="Depth distribution")
    roots_count = np.bincount(roots, minlength=3)
    axes[1].bar_label(axes[1].barh(feature_names, roots_count, color="#408A85"), padding=3)
    axes[1].set_xlim(0, roots_count.max() * 1.16)
    axes[1].set(title="First split across all trees", xlabel="Number of trees")
    axes[1].invert_yaxis()
    importance = forest.feature_importances_
    axes[2].barh(feature_names, importance, color="#BC884D")
    axes[2].set(title="Impurity-based importance", xlabel="Relative importance",
                xlim=(0, 1))
    axes[2].invert_yaxis()
    for index, value in enumerate(importance):
        axes[2].text(value + .015, index, f"{value:.1%}", va="center")
    fig.text(.5, .035, "Learned structure and importance of the refitted forest; feature importance measures impurity reduction.",
             ha="center", fontsize=9)
    fig.subplots_adjust(left=.07, right=.98, top=.78, bottom=.18, wspace=.65)
    save(fig, "09_selected_forest_structure")

    # Show one fitted estimator to illustrate its actual splitting rules.
    fig, ax = plt.subplots(figsize=(16, 8))
    plot_tree(estimators[0], max_depth=2, feature_names=["Clear z", "Red z", "Green z"],
              class_names=labels, filled=True, rounded=True, impurity=False,
              proportion=True, precision=2, fontsize=10, ax=ax)
    ax.set_title("C03-T03 | Tree 1 of 200, first three levels",
                 fontsize=19, fontweight="bold", pad=18)
    fig.text(.5, .035, "Thresholds use standardized inputs (z scores). Values follow class order: black matte, cardboard, colored craft, glossy, white printing.\nEllipses indicate deeper branches. The forest averages class probabilities across all 200 trees.",
             ha="center", fontsize=10)
    fig.subplots_adjust(left=.02, right=.98, top=.9, bottom=.08)
    save(fig, "09_selected_forest_example_tree")


if __name__ == "__main__":
    main()
