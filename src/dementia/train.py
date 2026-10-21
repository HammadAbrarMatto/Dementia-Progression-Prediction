"""Benchmark all models with leakage-free CV, write reports, and save the best model.

    python -m dementia.train                 # full run (3× repeated 5-fold)
    python -m dementia.train --repeats 1     # quick run
"""

from __future__ import annotations

import argparse
import json
import warnings
from datetime import date

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .data import (  # noqa: E402,E501
    FEATURES,
    PROJECT_ROOT,
    STAGE_LABELS,
    SUBJECT,
    annual_change_by_stage,
    load_longitudinal,
    xy_groups,
)
from .evaluate import confusion, leakage_free_cv, leaky_protocol  # noqa: E402
from .features import logistic  # noqa: E402
from .models import build_models  # noqa: E402
from .predict import MODEL_PATH  # noqa: E402
from .rpdpm import SubjectAlignedRPDPM  # noqa: E402

REPORTS = PROJECT_ROOT / "reports"
FIG = REPORTS / "figures"
METRICS = ["accuracy", "balanced_accuracy", "macro_f1", "macro_auc"]


def _plot_comparison(table: pd.DataFrame) -> None:
    t = table.sort_values("macro_auc")
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.55 * len(t) + 1.8))
    for ax, metric, title in ((axes[0], "macro_f1", "Macro F1"), (axes[1], "macro_auc", "Macro ROC-AUC")):
        colors = ["#e4572e" if "RPDPM" in n else "#4472c4" for n in t.index]
        ax.barh(t.index, t[metric], xerr=t[f"{metric}_std"], color=colors, capsize=3)
        ax.set_xlim(0, 1)
        ax.set_title(f"{title} (subject-grouped CV)")
        ax.grid(axis="x", alpha=0.3)
        for i, (v, s) in enumerate(zip(t[metric], t[f"{metric}_std"], strict=True)):
            ax.text(v + s + 0.02, i, f"{v:.3f}", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "model_comparison.png", dpi=130)
    plt.close(fig)


def _plot_leakage(table: pd.DataFrame) -> None:
    t = table.sort_values("accuracy")
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(t) + 1.5))
    ax.barh(y - 0.2, t["leaky_accuracy"], 0.4, label="Original protocol (leaky)", color="#bbbbbb")
    ax.barh(y + 0.2, t["accuracy"], 0.4, label="Subject-grouped CV (honest)", color="#4472c4")
    ax.set_yticks(y, t.index)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Accuracy")
    ax.set_title("Effect of oversample-before-split + shared subjects")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "leakage_effect.png", dpi=130)
    plt.close(fig)


def _plot_confusion(cm: np.ndarray, name: str) -> None:
    labels = list(STAGE_LABELS.values())
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(3), labels)
    ax.set_yticks(range(3), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{name}\nout-of-fold confusion matrix")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(FIG / "confusion_matrix.png", dpi=130)
    plt.close(fig)


def _plot_trajectories(X: pd.DataFrame, y: pd.Series) -> None:
    m = SubjectAlignedRPDPM().fit(X, y)
    z = m._z(X)
    t = np.linspace(m.train_dps_.min(), m.train_dps_.max(), 300)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, (ax, marker) in enumerate(zip(axes, m.biomarkers, strict=True)):
        for stage, color in zip((0, 1, 2), ("#4ecdc4", "#ffb000", "#e4572e"), strict=True):
            sel = y.to_numpy() == stage
            ax.scatter(m.train_dps_[sel], z[sel, i], s=14, alpha=0.6, color=color, label=STAGE_LABELS[stage])
        ax.plot(t, logistic(t, *m.params_[i]), color="black", lw=2.5, label="Fitted trajectory")
        for c in m.centers_:
            ax.axvline(c, ls=":", color="grey")
        ax.set_xlabel("Disease progression score (age + subject shift)")
        ax.set_ylabel(f"{marker} (z-score)")
        ax.set_title(f"{marker} trajectory")
        ax.legend(fontsize=8)
    fig.suptitle("Subject-aligned RPDPM: biomarker trajectories")
    fig.tight_layout()
    fig.savefig(FIG / "rpdpm_trajectories.png", dpi=130)
    plt.close(fig)


def _feature_importance(model) -> pd.Series | None:
    clf = model.named_steps.get("clf") if hasattr(model, "named_steps") else None
    if clf is None:
        return None
    if hasattr(clf, "feature_importances_"):
        vals = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        vals = np.abs(clf.coef_).mean(axis=0)  # mean |coef| across classes (standardised inputs)
    else:
        return None
    names = getattr(clf, "feature_names_in_", None)
    if names is None or len(names) != len(vals):
        names = [f"f{i}" for i in range(len(vals))]
    return pd.Series(vals, index=names).sort_values(ascending=False)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--select-by", default="macro_auc", choices=METRICS)
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    FIG.mkdir(parents=True, exist_ok=True)

    df = load_longitudinal()
    X, y, groups = xy_groups(df)
    print(f"Data: {len(df)} visits from {groups.nunique()} subjects · stages {y.value_counts().sort_index().to_dict()}")

    rows, oof = [], {}
    for name, model in build_models().items():
        fs, pred, prob = leakage_free_cv(model, X, y, groups, n_splits=args.folds, n_repeats=args.repeats)
        leaky = leaky_protocol(model, df, [*FEATURES, SUBJECT])
        row = {"model": name}
        for m in METRICS:
            row[m], row[f"{m}_std"] = fs[m].mean(), fs[m].std()
        row["leaky_accuracy"] = leaky["accuracy"]
        rows.append(row)
        oof[name] = pred
        print(f"  {name:<26} acc {row['accuracy']:.3f}  bal-acc {row['balanced_accuracy']:.3f}  "
              f"F1 {row['macro_f1']:.3f}  AUC {row['macro_auc']:.3f}   (leaky acc {row['leaky_accuracy']:.3f})")

    table = pd.DataFrame(rows).set_index("model").sort_values(args.select_by, ascending=False)
    best = table.index[0]
    print(f"\nBest by {args.select_by}: {best}")

    _plot_comparison(table)
    _plot_leakage(table)
    _plot_confusion(confusion(y, oof[best]), best)
    _plot_trajectories(X, y)

    final = build_models()[best].fit(X, y)
    annual = annual_change_by_stage(df)
    imp = _feature_importance(final)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "name": best, "cv": table.loc[best].to_dict(), "annual_change": annual,
                 "trained_on": str(date.today())}, MODEL_PATH)

    fmt = table[METRICS + ["leaky_accuracy"]].copy()
    for m in METRICS:
        fmt[m] = [f"{a:.3f} ± {s:.3f}" for a, s in zip(table[m], table[f"{m}_std"], strict=True)]
    fmt["leaky_accuracy"] = table["leaky_accuracy"].map("{:.3f}".format)
    md = [
        "# Results",
        "",
        f"Protocol: {args.repeats}× repeated {args.folds}-fold **StratifiedGroupKFold by subject** "
        f"({groups.nunique()} subjects, {len(df)} visits). Oversampling and all feature fitting happen inside "
        "training folds only. `leaky_accuracy` reproduces the original notebooks (oversample → random split) "
        "for comparison.",
        "",
        fmt.to_markdown(),
        "",
        f"**Selected model:** {best} (by {args.select_by}).",
        "",
        "## Median yearly change by baseline stage (drives the progression simulation)",
        "",
        annual.round(4).to_markdown(),
    ]
    if imp is not None:
        top = imp.head(12).round(4).to_frame("importance").to_markdown()
        md += ["", "## Top features of the selected model", "", top]
    (REPORTS / "results.md").write_text("\n".join(md) + "\n")
    (REPORTS / "metrics.json").write_text(json.dumps(table.round(4).reset_index().to_dict(orient="records"), indent=2))
    print(f"Reports → {REPORTS}  ·  model → {MODEL_PATH}")


if __name__ == "__main__":
    main()
