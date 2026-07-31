#!/usr/bin/env python3
"""Generate Study 2 manuscript figures from audited JSON only (no Study 1)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

AUDIT = Path(__file__).resolve().parents[1]
_S2_LEAKFREE = AUDIT / "reruns" / "study2_leakage_free" / "leakage_free_summary.json"
_S2_AWARE = AUDIT / "reruns" / "study2" / "leakage_aware_results.json"
_S2_NESTED = AUDIT / "reruns" / "study2_nested_cv" / "nested_cv_summary.json"
S2_PATH = _S2_LEAKFREE if _S2_LEAKFREE.exists() else _S2_AWARE
S2 = json.loads(S2_PATH.read_text())
NESTED = json.loads(_S2_NESTED.read_text()) if _S2_NESTED.exists() else None
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)
LEAKAGE_FREE = S2_PATH == _S2_LEAKFREE
PRED_DIR = (
    AUDIT / "reruns" / "study2_leakage_free"
    if LEAKAGE_FREE
    else AUDIT / "reruns" / "study2"
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})


def fig1_study2_classical():
    names = list(S2["results"].keys())
    test = [S2["results"][n]["test_balanced_accuracy"] * 100 for n in names]
    cv = [S2["results"][n]["cv_mean"] * 100 for n in names]
    cv_std = [S2["results"][n]["cv_std"] * 100 for n in names]
    champ = S2["champion_by_cv"]

    x = np.arange(len(names))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - w / 2, cv, w, yerr=cv_std, capsize=3, label="Training CV BA", color="#4C78A8")
    bars = ax.bar(x + w / 2, test, w, label="Held-out test BA", color="#F58518")
    for i, n in enumerate(names):
        if n == champ:
            bars[i].set_edgecolor("#333333")
            bars[i].set_linewidth(2)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("Balanced accuracy (%)")
    lo = min(min(cv) - max(cv_std), min(test)) - 1
    ax.set_ylim(max(90, lo), 100)
    ax.set_title(
        "Study 2 locked split (train-only feature selection + scaler)"
        if LEAKAGE_FREE
        else "Study 2 classical models (audited: train-only scaler)"
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    path = OUT / "figure1_study2_classical.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig2_confusion_champion():
    champ = S2["champion_by_cv"]
    cm = np.array(S2["results"][champ]["confusion_matrix"], dtype=float)
    classes = [c.replace("TCGA-", "") for c in sorted(
        [k for k in S2["results"][champ]["classification_report"] if k.startswith("TCGA-")]
    )]
    pred_path = PRED_DIR / "predictions.json"
    if pred_path.exists():
        preds = json.loads(pred_path.read_text())[champ]
        from sklearn.metrics import confusion_matrix
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        y_true = preds["y_true"]
        y_pred = preds["y_pred"]
        le.fit(sorted(set(y_true) | set(y_pred)))
        cm = confusion_matrix(le.transform(y_true), le.transform(y_pred))
        classes = [c.replace("TCGA-", "") for c in le.classes_]

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Locked-split confusion matrix ({champ})")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path = OUT / "figure2_confusion_champion.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig3_nested_cv():
    if not NESTED:
        return None
    scores = np.array(NESTED["outer_ba_scores"]) * 100
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.scatter(np.arange(1, len(scores) + 1), scores, color="#4C78A8", s=40, zorder=3)
    ax.axhline(NESTED["outer_ba_mean"] * 100, color="#F58518", ls="--",
               label=f"Mean {NESTED['outer_ba_mean']*100:.2f}%")
    lo, hi = NESTED["outer_ba_ci95"]
    ax.axhspan(lo * 100, hi * 100, color="#F58518", alpha=0.15, label="95% CI")
    ax.set_xlabel("Outer fold index (repeats × folds)")
    ax.set_ylabel("Outer-test balanced accuracy (%)")
    ax.set_ylim(max(90, scores.min() - 2), 100)
    ax.set_title("Nested CV outer-test scores (Tier A-strict)")
    ax.legend(frameon=False)
    fig.tight_layout()
    path = OUT / "figure3_nested_cv.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig4_scaler_vs_leakfree():
    aware_path = AUDIT / "reruns" / "study2" / "leakage_aware_results.json"
    if not aware_path.exists() or not LEAKAGE_FREE:
        return None
    aware = json.loads(aware_path.read_text())
    names = [n for n in S2["results"] if n in aware["results"]]
    prior = [aware["results"][n]["test_balanced_accuracy"] * 100 for n in names]
    now = [S2["results"][n]["test_balanced_accuracy"] * 100 for n in names]
    x = np.arange(len(names))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - w / 2, prior, w, label="Audited (scaler-only)", color="#B279A2")
    ax.bar(x + w / 2, now, w, label="Leakage-free (train-only FS)", color="#54A24B")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("Test balanced accuracy (%)")
    ax.set_ylim(90, 100)
    ax.set_title("Scaler-only audit vs train-only feature selection")
    ax.legend(frameon=False)
    fig.tight_layout()
    path = OUT / "figure4_original_vs_audited.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    paths = [
        fig1_study2_classical(),
        fig2_confusion_champion(),
        fig3_nested_cv(),
        fig4_scaler_vs_leakfree(),
    ]
    paths = [p for p in paths if p is not None]
    manifest = {
        "figures": [str(p.relative_to(AUDIT)) for p in paths],
        "study2_source": str(S2_PATH.relative_to(AUDIT)),
        "nested_available": NESTED is not None,
        "leakage_free": LEAKAGE_FREE,
    }
    (OUT / "figure_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Wrote", paths)


if __name__ == "__main__":
    main()
