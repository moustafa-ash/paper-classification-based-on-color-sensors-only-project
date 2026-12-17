"""Regenerate Jana's publication figures solely from the locked tuning CSVs.

Presentation-only refinement: no dataset loading, preprocessing, training,
model selection, lock modification, or independent test access.
"""
from pathlib import Path
from hashlib import sha256
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"baseline":"#A7B6C4", "tuned":"#156B89", "accent":"#C15B27"}


def main(root=ROOT):
    results = Path(root)/"results/hyperparameter_tuning"
    figures = Path(root)/"images/figures"
    figures.mkdir(parents=True, exist_ok=True)
    comparison = pd.read_csv(results/"baseline_vs_tuned.csv")
    experiments = pd.read_csv(results/"tuning_experiments.csv")
    folds = pd.read_csv(results/"tuning_fold_metrics.csv")
    reports = pd.read_csv(results/"tuned_oof_class_metrics.csv")
    stems = []

    def save(fig, stem):
        for suffix in ("png","pdf"):
            fig.savefig(figures/f"{stem}.{suffix}", dpi=300, bbox_inches="tight",
                        facecolor="white")
        stems.append(stem)
        plt.close(fig)

    with plt.rc_context({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.labelcolor":"#243543","text.color":"#243543"}):
        labels = [f"{r.candidate_id} {r.model}\n{r.feature_set} / {r.strategy}" for r in comparison.itertuples()]
        fig, ax = plt.subplots(figsize=(10,6.1),layout="constrained")
        y = np.arange(len(labels))
        ax.barh(y-.19,comparison.baseline_macro_f1,.34,color=COLORS["baseline"],label="Original baseline")
        ax.barh(y+.19,comparison.mean_macro_f1,.34,color=COLORS["tuned"],label="Best trial")
        for i,r in enumerate(comparison.itertuples()):
            ax.text(r.baseline_macro_f1+.012,i-.19,f"{r.baseline_macro_f1:.3f}",va="center",fontsize=9)
            ax.text(r.mean_macro_f1+.012,i+.19,f"{r.mean_macro_f1:.3f}",va="center",fontsize=9,fontweight="bold")
        ax.set(yticks=y,yticklabels=labels,xlim=(0,1),xlabel="Mean validation Macro F1")
        ax.invert_yaxis()
        ax.set_title("Baseline versus tuned candidates",loc="left",pad=36,fontweight="bold")
        ax.legend(loc="upper left",bbox_to_anchor=(0,1.065),ncols=2,frameon=False)
        ax.grid(axis="x",alpha=.14); ax.set_axisbelow(True)
        save(fig,"07_baseline_vs_tuned")

        fig, ax = plt.subplots(figsize=(9,4.7),layout="constrained")
        for i,r in enumerate(comparison.itertuples()):
            values=experiments.loc[(experiments.candidate_id==r.candidate_id)&(experiments.status=="ok"),"mean_macro_f1"]
            ax.scatter(np.full(len(values),i)+np.linspace(-.20,.20,len(values)),values,
                       color="#7DA4B5",alpha=.65,s=23)
            ax.scatter(i,r.mean_macro_f1,marker="D",color=COLORS["accent"],s=50,zorder=4)
            ax.text(i,r.mean_macro_f1+.004,f"{r.mean_macro_f1:.3f}",ha="center",fontsize=9)
        low=float(experiments.loc[experiments.status=="ok","mean_macro_f1"].min())
        ax.set(xticks=range(len(labels)),xticklabels=comparison.candidate_id,
               ylabel="Mean validation Macro F1 (zoomed scale)",
               ylim=(max(0,np.floor((low-.02)*20)/20), max(.82, comparison.mean_macro_f1.max() + .02)))
        ax.set_title("Hyperparameter search: 24 trials per candidate",loc="left",fontweight="bold",pad=24)
        ax.text(0,1.025,"Diamond marks the best trial for each candidate",transform=ax.transAxes,fontsize=9)
        ax.grid(axis="y",alpha=.17); ax.set_axisbelow(True)
        save(fig,"07_hyperparameter_search")

        fig, ax=plt.subplots(figsize=(9,4.9),layout="constrained")
        symbols=["o","s","^","D","P","X"]
        palette=["#156B89","#C15B27","#367C58","#914C79","#927621","#76889A"]
        for i,r in enumerate(comparison.itertuples()):
            pts=folds.loc[(folds.trial_id==r.trial_id)&(folds.status=="ok")].sort_values("fold")
            ax.plot(pts.fold,pts.macro_f1,marker=symbols[i],color=palette[i],label=r.candidate_id,
                    linewidth=2 if i==0 else 1.25,linestyle="-" if i==0 else "--")
        ax.set(xticks=[1,2,3,4,5],ylim=(min(.6, folds.loc[folds.trial_id.isin(comparison.trial_id), "macro_f1"].min() - .02), max(.9, folds.loc[folds.trial_id.isin(comparison.trial_id), "macro_f1"].max() + .02)),xlabel="Frozen validation fold",
               ylabel="Macro F1 (zoomed scale)")
        ax.set_title("Fold-to-fold consistency of tuned candidates",loc="left",fontweight="bold",pad=38)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,1.07),ncols=6,frameon=False)
        ax.grid(axis="y",alpha=.15); ax.set_axisbelow(True)
        save(fig,"07_validation_fold_consistency")

        selected=reports.loc[reports.candidate_id.eq(comparison.iloc[0].candidate_id)]
        fig, ax=plt.subplots(figsize=(9,4.9),layout="constrained")
        x=np.arange(len(selected))
        for k,(metric,color,label) in enumerate([("precision","#7DA4B5","Precision"),("recall",COLORS["tuned"],"Recall"),("f1-score",COLORS["accent"],"F1 score")]):
            ax.bar(x+(k-1)*.24,selected[metric],.23,label=label,color=color)
        for i,v in enumerate(selected["recall"]):
            ax.text(i,min(1.02,v+.023),f"{v:.2f}",ha="center",fontsize=9)
        ax.set(xticks=x,xticklabels=[v.replace(" paper","\npaper") for v in selected["class"]],
               ylim=(0,1.08),ylabel="Score")
        ax.set_title("Selected pipeline: real out-of-fold class metrics",loc="left",fontweight="bold",pad=38)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,1.07),ncols=3,frameon=False)
        ax.grid(axis="y",alpha=.15); ax.set_axisbelow(True)
        save(fig,"07_selected_per_class_metrics")

    def digest(path):
        return sha256(path.read_bytes()).hexdigest()

    inputs=["baseline_vs_tuned.csv","tuning_experiments.csv","tuning_fold_metrics.csv","tuned_oof_class_metrics.csv"]
    provenance={"purpose":"Presentation-only refinement of four existing 07 figures",
                "source_sha256":digest(Path(__file__)),
                "input_sha256":{name:digest(results/name) for name in inputs},
                "selected_pipeline_sha256":digest(results/"selected_pipeline.json"),
                "output_sha256":{f"{stem}.{ext}":digest(figures/f"{stem}.{ext}")
                                 for stem in stems for ext in ("png","pdf")},
                "independent_test_samples_used":0}
    (results/"figure_refinement_run.json").write_text(json.dumps(provenance,indent=2)+"\n")


if __name__=="__main__":
    main()
