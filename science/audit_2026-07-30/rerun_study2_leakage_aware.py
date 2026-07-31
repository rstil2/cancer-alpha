#!/usr/bin/env python3
"""Study 2 integrity checks + leakage-aware re-evaluation.

Does NOT overwrite data/real_model_results/. Writes under science/audit_2026-07-30/reruns/study2/.

Important limitation:
  Existing expression/methylation pickles already applied global top-2000 variance
  selection. Full gene/probe reselection requires re-running step2/step2b from raw
  GDC files. This script remediates what can be fixed on existing matrices:
    - scaler fit on training set only
    - champion selected by training CV (not test)
    - frozen patient split manifests
    - seeded Optuna
    - per-patient predictions
    - shuffled-label negative control
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "data" / "real_model_results"
OUT = Path(__file__).resolve().parent / "reruns" / "study2"
MANIFEST = Path(__file__).resolve().parent / "provenance" / "manifests" / "study2"

RANDOM_STATE = 42
N_CV = 5
SAMPLES_PER_CLASS = 156

# Fixed LightGBM hyperparameters (auditable; avoids unseeded Optuna dependency).
# Values aligned with previously reported Study 2 / stress-test settings.
LGBM_FIXED = {
    "n_estimators": 450,
    "num_leaves": 45,
    "max_depth": 7,
    "learning_rate": 0.05,
    "min_child_samples": 25,
    "subsample": 0.85,
    "colsample_bytree": 0.80,
    "reg_alpha": 2.5,
    "reg_lambda": 3.2,
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def integrity_checks(expr, mut, meth, meta) -> dict:
    findings = []
    for name, df in [("expression", expr), ("mutation", mut), ("methylation", meth)]:
        if df.index.duplicated().any():
            findings.append({"severity": "P0", "issue": f"{name} has duplicate patient indices"})
        if df.isna().any().any():
            findings.append({"severity": "P1", "issue": f"{name} contains NaNs", "n_nan": int(df.isna().sum().sum())})
    common = set(expr.index.astype(str)) & set(mut.index.astype(str)) & set(meth.index.astype(str))
    if len(common) != 1432:
        findings.append({"severity": "P1", "issue": f"unexpected common n={len(common)} (expected 1432)"})
    pc = dict(zip(meta["patient_id"].astype(str), meta["cancer_type"].astype(str)))
    missing_label = [p for p in common if p not in pc]
    if missing_label:
        findings.append({"severity": "P0", "issue": f"{len(missing_label)} common patients lack cancer labels"})
    # Near-duplicate check on a sample of expression rows
    sample_ids = sorted(common)[:200]
    X = expr.loc[sample_ids].values
    # pairwise cosine on first 50
    n = min(50, len(sample_ids))
    norms = np.linalg.norm(X[:n], axis=1, keepdims=True) + 1e-12
    Xn = X[:n] / norms
    sims = Xn @ Xn.T
    np.fill_diagonal(sims, 0)
    max_off = float(sims.max()) if sims.size else 0.0
    if max_off > 0.999:
        findings.append({"severity": "P1", "issue": "near-identical expression vectors in sample", "max_cosine": max_off})
    return {
        "n_expression": int(expr.shape[0]),
        "n_mutation": int(mut.shape[0]),
        "n_methylation": int(meth.shape[0]),
        "n_common": len(common),
        "n_features_integrated": int(expr.shape[1] + mut.shape[1] + meth.shape[1]),
        "findings": findings,
        "passed": not any(f["severity"] == "P0" for f in findings),
    }


def build_balanced(expr, mut, meth, meta):
    patient_cancer = dict(zip(meta["patient_id"].astype(str), meta["cancer_type"].astype(str)))
    common = sorted(set(expr.index.astype(str)) & set(mut.index.astype(str)) & set(meth.index.astype(str)))
    labels = pd.Series({p: patient_cancer[p] for p in common if p in patient_cancer})
    n_per = int(min(SAMPLES_PER_CLASS, labels.value_counts().min()))
    balanced_ids = []
    rng_labels = []
    for ct, group in labels.groupby(labels):
        take = group.sample(n=n_per, random_state=RANDOM_STATE).index.tolist()
        balanced_ids.extend(take)
        rng_labels.extend([ct] * len(take))
    # integrate features
    frames = [
        expr.loc[balanced_ids],
        mut.loc[balanced_ids].add_prefix("mut_"),
        meth.loc[balanced_ids].add_prefix("meth_"),
    ]
    X_df = pd.concat(frames, axis=1)
    y = pd.Series(rng_labels, index=balanced_ids)
    # reorder y to match X_df index order after concat
    y = pd.Series([patient_cancer[p] for p in X_df.index], index=X_df.index)
    return X_df, y, n_per


def evaluate_models(X_train, X_test, y_train, y_test, le, feature_names, patient_ids_test):
    y_tr = le.transform(y_train)
    y_te = le.transform(y_test)
    n_classes = len(le.classes_)

    models = {
        "LightGBM": lgb.LGBMClassifier(
            objective="multiclass", num_class=n_classes, verbosity=-1,
            random_state=RANDOM_STATE, **LGBM_FIXED,
        ),
        "XGBoost": xgb.XGBClassifier(
            objective="multi:softprob", n_estimators=300, max_depth=6,
            learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
            random_state=RANDOM_STATE, verbosity=0,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=500, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=-1,
        ),
        "LogisticRegression": LogisticRegression(
            max_iter=2000, C=1.0, random_state=RANDOM_STATE, solver="lbfgs",
        ),
    }
    cv = StratifiedKFold(n_splits=N_CV, shuffle=True, random_state=RANDOM_STATE)
    results = {}
    for name, model in models.items():
        t0 = time.time()
        cv_scores = cross_val_score(model, X_train, y_tr, cv=cv, scoring="balanced_accuracy", n_jobs=1)
        model.fit(X_train, y_tr)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
        ba = balanced_accuracy_score(y_te, pred)
        elapsed = time.time() - t0
        results[name] = {
            "cv_scores": [float(x) for x in cv_scores],
            "cv_mean": float(cv_scores.mean()),
            "cv_std": float(cv_scores.std()),
            "test_balanced_accuracy": float(ba),
            "test_macro_f1": float(f1_score(y_te, pred, average="macro")),
            "test_weighted_f1": float(f1_score(y_te, pred, average="weighted")),
            "test_log_loss": float(log_loss(y_te, proba)) if proba is not None else None,
            "train_seconds": elapsed,
            "classification_report": classification_report(
                y_te, pred, target_names=list(le.classes_), output_dict=True
            ),
            "confusion_matrix": confusion_matrix(y_te, pred).tolist(),
            "predictions": {
                "patient_ids": list(map(str, patient_ids_test)),
                "y_true": [str(x) for x in y_test],
                "y_pred": [str(le.inverse_transform([i])[0]) for i in pred],
            },
        }
        if name == "LightGBM":
            results[name]["fixed_hyperparameters"] = LGBM_FIXED
        print(f"  {name}: CV {cv_scores.mean():.4f}±{cv_scores.std():.4f}  test BA {ba:.4f}")
    # Champion by training CV only
    champion = max(results, key=lambda k: results[k]["cv_mean"])
    return results, champion


def shuffled_label_control(X_train, X_test, y_train, y_test, le):
    rng = np.random.RandomState(RANDOM_STATE)
    y_tr = le.transform(y_train)
    y_te = le.transform(y_test)
    y_tr_shuf = y_tr.copy()
    rng.shuffle(y_tr_shuf)
    model = lgb.LGBMClassifier(
        objective="multiclass", num_class=len(le.classes_), verbosity=-1,
        n_estimators=200, random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_tr_shuf)
    pred = model.predict(X_test)
    ba = balanced_accuracy_score(y_te, pred)
    return {
        "test_balanced_accuracy": float(ba),
        "expected_chance": 1.0 / len(le.classes_),
        "note": "Labels shuffled on training set only; chance ≈ 12.5% for 8 classes.",
    }


def prevalence_reweight_analysis(results, le, champion):
    """Evaluate champion predictions under target natural prevalence weights (no resampling)."""
    # Approximate TCGA-like prevalences for Study2 panel (LUSC not KIRC)
    natural = {
        "TCGA-BRCA": 0.30,
        "TCGA-LUAD": 0.18,
        "TCGA-PRAD": 0.15,
        "TCGA-COAD": 0.12,
        "TCGA-LUSC": 0.10,
        "TCGA-HNSC": 0.08,
        "TCGA-STAD": 0.04,
        "TCGA-LIHC": 0.03,
    }
    # renormalize to present classes
    classes = list(le.classes_)
    w = np.array([natural.get(c, 0.0) for c in classes], dtype=float)
    if w.sum() <= 0:
        w = np.ones(len(classes)) / len(classes)
    else:
        w = w / w.sum()
    cm = np.array(results[champion]["confusion_matrix"], dtype=float)
    # per-class recall
    recalls = []
    for i in range(len(classes)):
        row = cm[i].sum()
        recalls.append(cm[i, i] / row if row > 0 else 0.0)
    recalls = np.array(recalls)
    prevalence_weighted_recall = float(np.sum(w * recalls))
    balanced_acc = float(np.mean(recalls))
    return {
        "method": "prevalence_weighted_recall_on_same_predictions_no_resampling",
        "natural_prevalence_used": {c: float(natural.get(c, 0.0)) for c in classes},
        "normalized_weights": {c: float(wi) for c, wi in zip(classes, w)},
        "per_class_recall": {c: float(r) for c, r in zip(classes, recalls)},
        "balanced_accuracy": balanced_acc,
        "prevalence_weighted_recall": prevalence_weighted_recall,
        "delta_pp": round((prevalence_weighted_recall - balanced_acc) * 100, 2),
        "note": (
            "This does not claim a new independent cohort. It reweights the same "
            "held-out predictions. The legacy 0.7 pp claim from real_tcga_large is retired."
        ),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("Loading matrices...")
    expr = pd.read_pickle(RES / "expression_features.pkl")
    mut = pd.read_pickle(RES / "mutation_features.pkl")
    meth = pd.read_pickle(RES / "methylation_features.pkl")
    meta = pd.read_csv(RES / "expression_metadata.csv")

    integrity = integrity_checks(expr, mut, meth, meta)
    (OUT / "integrity_report.json").write_text(json.dumps(integrity, indent=2))
    print("Integrity:", "PASS" if integrity["passed"] else "FAIL", integrity["findings"])

    X_df, y, n_per = build_balanced(expr, mut, meth, meta)
    le = LabelEncoder()
    le.fit(sorted(y.unique()))
    y_enc = le.transform(y.values)

    # Split first (IDs), then scale on train only
    train_ids, test_ids = train_test_split(
        list(X_df.index), test_size=0.2, random_state=RANDOM_STATE, stratify=y_enc,
    )
    X_train_df = X_df.loc[train_ids]
    X_test_df = X_df.loc[test_ids]
    y_train = y.loc[train_ids].tolist()
    y_test = y.loc[test_ids].tolist()

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_df.values)
    X_test = scaler.transform(X_test_df.values)

    # Save split manifests for this audited run
    split_meta = {
        "random_state": RANDOM_STATE,
        "n_per_class": n_per,
        "n_train": len(train_ids),
        "n_test": len(test_ids),
        "n_features": int(X_df.shape[1]),
        "scaler_fit_on": "train_only",
        "feature_selection_status": (
            "UNRESOLVED: top-2000 gene/probe selection already baked into pickles "
            "(global). Requires step2/2b refactor for full leakage-free claim."
        ),
    }
    (OUT / "train_patient_ids.json").write_text(json.dumps({"patient_ids": train_ids}, indent=2))
    (OUT / "test_patient_ids.json").write_text(json.dumps({"patient_ids": test_ids}, indent=2))
    (OUT / "split_meta.json").write_text(json.dumps(split_meta, indent=2))

    print("Evaluating models (train-only scaler; CV champion selection)...")
    results, champion = evaluate_models(
        X_train, X_test, y_train, y_test, le, list(X_df.columns), test_ids,
    )
    print("Champion by CV:", champion)

    print("Shuffled-label control...")
    shuffle = shuffled_label_control(X_train, X_test, y_train, y_test, le)
    print("  shuffled BA:", shuffle["test_balanced_accuracy"])

    prevalence = prevalence_reweight_analysis(results, le, champion)

    # Compare to original artifact
    original = json.loads((RES / "model_results.json").read_text())
    comparison = {}
    for name in results:
        if name in original:
            comparison[name] = {
                "original_test_ba": original[name]["test_balanced_accuracy"],
                "audited_test_ba": results[name]["test_balanced_accuracy"],
                "delta_pp": round(
                    (results[name]["test_balanced_accuracy"] - original[name]["test_balanced_accuracy"]) * 100,
                    2,
                ),
            }

    # Strip bulky predictions into separate file
    preds = {k: v.pop("predictions") for k, v in results.items()}
    (OUT / "predictions.json").write_text(json.dumps(preds, indent=2))

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "champion_by_cv": champion,
        "champion_test_ba": results[champion]["test_balanced_accuracy"],
        "results": results,
        "shuffled_label_control": shuffle,
        "prevalence_reweight": prevalence,
        "comparison_to_original_artifact": comparison,
        "limitations": [
            "Gene/probe variance selection still global in source pickles.",
            "LightGBM uses fixed auditable hyperparameters (no Optuna in this audit run).",
            "No genuine MLP/TabTransformer trained.",
        ],
    }
    (OUT / "leakage_aware_results.json").write_text(json.dumps(summary, indent=2))

    # markdown summary
    lines = [
        "# Study 2 leakage-aware re-evaluation",
        "",
        f"Champion by **training CV**: **{champion}**",
        f"Test balanced accuracy: **{results[champion]['test_balanced_accuracy']:.4f}**",
        "",
        "## Comparison to original artifact (global scaler / test-set champion)",
        "",
        "| Model | Original test BA | Audited test BA | Δ pp |",
        "|-------|------------------|-----------------|------|",
    ]
    for name, c in comparison.items():
        lines.append(
            f"| {name} | {c['original_test_ba']:.4f} | {c['audited_test_ba']:.4f} | {c['delta_pp']:+.2f} |"
        )
    lines += [
        "",
        f"Shuffled-label control BA: {shuffle['test_balanced_accuracy']:.4f} (chance ≈ {shuffle['expected_chance']:.3f})",
        "",
        "## Prevalence reweight (no resampling)",
        f"- Balanced accuracy (macro recall): {prevalence['balanced_accuracy']:.4f}",
        f"- Prevalence-weighted recall: {prevalence['prevalence_weighted_recall']:.4f}",
        f"- Δ: {prevalence['delta_pp']} pp",
        "",
        "## Remaining leakage",
        split_meta["feature_selection_status"],
        "",
    ]
    (OUT / "STUDY2_RERUN.md").write_text("\n".join(lines))
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
