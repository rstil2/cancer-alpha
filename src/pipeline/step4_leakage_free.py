#!/usr/bin/env python3
"""Leakage-free Study 2 train/evaluate using wide feature matrices.

Requires:
  data/real_model_results/expression_features_wide.pkl
  data/real_model_results/methylation_features_wide.pkl
  data/real_model_results/mutation_features.pkl
  data/real_model_results/expression_metadata.csv

Pipeline:
  balance → stratified split → top-2000 gene/probe variance on TRAIN only
  → StandardScaler on TRAIN only → CV champion → held-out test
  → shuffled-label control → prevalence reweight

Writes to data/real_model_results_leakage_free/ and
science/audit_2026-07-30/reruns/study2_leakage_free/
"""

from __future__ import annotations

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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC = PROJECT_ROOT / "data" / "real_model_results"
OUT = PROJECT_ROOT / "data" / "real_model_results_leakage_free"
AUDIT_OUT = PROJECT_ROOT / "science" / "audit_2026-07-30" / "reruns" / "study2_leakage_free"

RANDOM_STATE = 42
N_CV = 5
TOP_N = 2000
SAMPLES_PER_CLASS = 156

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


def select_top_variance(df: pd.DataFrame, train_ids, top_n: int) -> list[str]:
    train = df.loc[train_ids]
    # float16 → float64 for stable variance
    variances = train.astype(np.float64).var(axis=0)
    return list(variances.nlargest(top_n).index)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    AUDIT_OUT.mkdir(parents=True, exist_ok=True)

    for req in [
        SRC / "expression_features_wide.pkl",
        SRC / "methylation_features_wide.pkl",
        SRC / "mutation_features.pkl",
        SRC / "expression_metadata.csv",
    ]:
        if not req.exists():
            raise FileNotFoundError(
                f"Missing {req}. Run step2_expression_features.py and "
                f"step2b_methylation_features.py first (wide outputs)."
            )

    print("Loading wide matrices...")
    expr = pd.read_pickle(SRC / "expression_features_wide.pkl")
    meth = pd.read_pickle(SRC / "methylation_features_wide.pkl")
    mut = pd.read_pickle(SRC / "mutation_features.pkl")
    meta = pd.read_csv(SRC / "expression_metadata.csv")
    patient_cancer = dict(zip(meta["patient_id"].astype(str), meta["cancer_type"].astype(str)))

    common = sorted(
        set(expr.index.astype(str)) & set(meth.index.astype(str)) & set(mut.index.astype(str))
    )
    labels = pd.Series({p: patient_cancer[p] for p in common if p in patient_cancer})
    labels = labels[labels.notna()]
    print(f"  Common multimodal patients: {len(labels)}")
    print(f"  Wide expr {expr.shape}, meth {meth.shape}, mut {mut.shape}")

    n_per = int(min(SAMPLES_PER_CLASS, labels.value_counts().min()))
    balanced_ids = []
    for ct, group in labels.groupby(labels):
        balanced_ids.extend(group.sample(n=n_per, random_state=RANDOM_STATE).index.tolist())
    y = labels.loc[balanced_ids]
    le = LabelEncoder()
    le.fit(sorted(y.unique()))
    y_enc = le.transform(y.values)

    train_ids, test_ids = train_test_split(
        balanced_ids, test_size=0.2, random_state=RANDOM_STATE, stratify=y_enc
    )
    print(f"  Balanced {len(balanced_ids)}; train {len(train_ids)}; test {len(test_ids)}")

    print(f"Selecting top-{TOP_N} genes/probes on TRAIN only...")
    gene_cols = select_top_variance(expr, train_ids, TOP_N)
    probe_cols = select_top_variance(meth, train_ids, TOP_N)
    print(f"  Selected {len(gene_cols)} genes, {len(probe_cols)} probes")

    X_expr = expr.loc[balanced_ids, gene_cols].astype(np.float32)
    X_meth = meth.loc[balanced_ids, probe_cols].astype(np.float32)
    X_meth.columns = [f"meth_{c}" for c in X_meth.columns]
    X_mut = mut.loc[balanced_ids].astype(np.float32)
    X_mut.columns = [f"mut_{c}" for c in X_mut.columns]
    X_df = pd.concat([X_expr, X_mut, X_meth], axis=1)
    y_bal = y.loc[X_df.index]

    X_train_df = X_df.loc[train_ids]
    X_test_df = X_df.loc[test_ids]
    y_train = y_bal.loc[train_ids].tolist()
    y_test = y_bal.loc[test_ids].tolist()

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_df.values)
    X_test = scaler.transform(X_test_df.values)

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
        print(f"  Training {name}...")
        cv_scores = cross_val_score(
            model, X_train, y_tr, cv=cv, scoring="balanced_accuracy", n_jobs=1
        )
        model.fit(X_train, y_tr)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
        ba = balanced_accuracy_score(y_te, pred)
        results[name] = {
            "cv_scores": [float(x) for x in cv_scores],
            "cv_mean": float(cv_scores.mean()),
            "cv_std": float(cv_scores.std()),
            "test_balanced_accuracy": float(ba),
            "test_macro_f1": float(f1_score(y_te, pred, average="macro")),
            "test_weighted_f1": float(f1_score(y_te, pred, average="weighted")),
            "test_log_loss": float(log_loss(y_te, proba)) if proba is not None else None,
            "train_seconds": time.time() - t0,
            "classification_report": classification_report(
                y_te, pred, target_names=list(le.classes_), output_dict=True
            ),
            "confusion_matrix": confusion_matrix(y_te, pred).tolist(),
            "predictions": {
                "patient_ids": list(map(str, test_ids)),
                "y_true": [str(x) for x in y_test],
                "y_pred": [str(le.inverse_transform([i])[0]) for i in pred],
            },
        }
        print(f"    CV {cv_scores.mean():.4f}±{cv_scores.std():.4f}  test {ba:.4f}")

    champion = max(results, key=lambda k: results[k]["cv_mean"])

    # Shuffled-label control
    rng = np.random.RandomState(RANDOM_STATE)
    y_shuf = y_tr.copy()
    rng.shuffle(y_shuf)
    ctrl = lgb.LGBMClassifier(
        objective="multiclass", num_class=n_classes, verbosity=-1,
        n_estimators=200, random_state=RANDOM_STATE,
    )
    ctrl.fit(X_train, y_shuf)
    shuffle_ba = float(balanced_accuracy_score(y_te, ctrl.predict(X_test)))

    # Prevalence reweight
    natural = {
        "TCGA-BRCA": 0.30, "TCGA-LUAD": 0.18, "TCGA-PRAD": 0.15, "TCGA-COAD": 0.12,
        "TCGA-LUSC": 0.10, "TCGA-HNSC": 0.08, "TCGA-STAD": 0.04, "TCGA-LIHC": 0.03,
    }
    classes = list(le.classes_)
    w = np.array([natural.get(c, 0.0) for c in classes], dtype=float)
    w = w / w.sum()
    cm = np.array(results[champion]["confusion_matrix"], dtype=float)
    recalls = np.array([
        cm[i, i] / cm[i].sum() if cm[i].sum() > 0 else 0.0 for i in range(len(classes))
    ])
    prevalence = {
        "method": "prevalence_weighted_recall_no_resampling",
        "balanced_accuracy": float(recalls.mean()),
        "prevalence_weighted_recall": float(np.sum(w * recalls)),
        "delta_pp": round((float(np.sum(w * recalls)) - float(recalls.mean())) * 100, 2),
        "per_class_recall": {c: float(r) for c, r in zip(classes, recalls)},
    }

    preds = {k: v.pop("predictions") for k, v in results.items()}
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "protocol": "leakage_free_train_only_feature_selection_and_scaling",
        "n_features": int(X_df.shape[1]),
        "n_train": len(train_ids),
        "n_test": len(test_ids),
        "top_n_per_modality": TOP_N,
        "champion_by_cv": champion,
        "champion_test_ba": results[champion]["test_balanced_accuracy"],
        "results": results,
        "shuffled_label_control": {
            "test_balanced_accuracy": shuffle_ba,
            "expected_chance": 1.0 / n_classes,
        },
        "prevalence_reweight": prevalence,
        "selected_genes": gene_cols,
        "selected_probes": probe_cols,
    }

    # Persist
    with open(OUT / "model_results.json", "w") as f:
        json.dump({k: {kk: vv for kk, vv in r.items()} for k, r in results.items()}, f, indent=2)
    with open(OUT / "leakage_free_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(OUT / "train_patient_ids.json", "w") as f:
        json.dump({"patient_ids": list(map(str, train_ids))}, f, indent=2)
    with open(OUT / "test_patient_ids.json", "w") as f:
        json.dump({"patient_ids": list(map(str, test_ids))}, f, indent=2)
    with open(OUT / "selected_genes.json", "w") as f:
        json.dump(gene_cols, f, indent=2)
    with open(OUT / "selected_probes.json", "w") as f:
        json.dump(probe_cols, f, indent=2)
    with open(OUT / "predictions.json", "w") as f:
        json.dump(preds, f, indent=2)
    pd.Series(list(X_df.columns)).to_csv(OUT / "feature_names.csv", index=False, header=False)

    # Mirror to audit folder
    for name in [
        "leakage_free_summary.json", "predictions.json",
        "train_patient_ids.json", "test_patient_ids.json",
    ]:
        (AUDIT_OUT / name).write_text((OUT / name).read_text())

    md = [
        "# Study 2 leakage-free evaluation",
        "",
        f"Champion by CV: **{champion}**",
        f"Test BA: **{results[champion]['test_balanced_accuracy']:.4f}**",
        f"Features: {X_df.shape[1]} (train-only top-{TOP_N} expr + meth + mutations)",
        f"Shuffled-label BA: {shuffle_ba:.4f}",
        "",
        "| Model | CV BA | Test BA |",
        "|-------|------:|--------:|",
    ]
    for n, r in results.items():
        md.append(
            f"| {n} | {r['cv_mean']:.4f}±{r['cv_std']:.4f} | {r['test_balanced_accuracy']:.4f} |"
        )
    (AUDIT_OUT / "STUDY2_LEAKAGE_FREE.md").write_text("\n".join(md) + "\n")
    print("Wrote", OUT)
    print("Champion", champion, results[champion]["test_balanced_accuracy"])


if __name__ == "__main__":
    main()
