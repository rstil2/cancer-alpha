#!/usr/bin/env python3
"""Shared helpers for Study 2 leakage-free and nested-CV evaluation."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

TOP_N = 2000
SAMPLES_PER_CLASS = 156
RANDOM_STATE = 42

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


def select_top_variance(df: pd.DataFrame, train_ids, top_n: int = TOP_N) -> list[str]:
    """Select top-variance columns using TRAIN rows only."""
    train = df.loc[list(train_ids)]
    variances = train.astype(np.float64).var(axis=0)
    return list(variances.nlargest(top_n).index)


def build_balanced_ids(labels: pd.Series, n_per: int | None = None, seed: int = RANDOM_STATE) -> list[str]:
    n = int(min(n_per or SAMPLES_PER_CLASS, labels.value_counts().min()))
    balanced_ids: list[str] = []
    for _, group in labels.groupby(labels):
        balanced_ids.extend(group.sample(n=n, random_state=seed).index.astype(str).tolist())
    return balanced_ids


def assemble_matrix(
    expr: pd.DataFrame,
    meth: pd.DataFrame,
    mut: pd.DataFrame,
    patient_ids,
    gene_cols: list[str],
    probe_cols: list[str],
) -> pd.DataFrame:
    ids = list(map(str, patient_ids))
    X_expr = expr.loc[ids, gene_cols].astype(np.float32)
    X_meth = meth.loc[ids, probe_cols].astype(np.float32)
    X_meth = X_meth.copy()
    X_meth.columns = [f"meth_{c}" for c in X_meth.columns]
    X_mut = mut.loc[ids].astype(np.float32).copy()
    X_mut.columns = [f"mut_{c}" for c in X_mut.columns]
    return pd.concat([X_expr, X_mut, X_meth], axis=1)


def fit_scaler_transform(
    X_train: pd.DataFrame, X_test: pd.DataFrame | None = None
) -> tuple[np.ndarray, np.ndarray | None, StandardScaler]:
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train.values)
    X_te = scaler.transform(X_test.values) if X_test is not None else None
    return X_tr, X_te, scaler


def make_models(n_classes: int, random_state: int = RANDOM_STATE) -> dict[str, Any]:
    return {
        "LightGBM": lgb.LGBMClassifier(
            objective="multiclass",
            num_class=n_classes,
            verbosity=-1,
            random_state=random_state,
            **LGBM_FIXED,
        ),
        "XGBoost": xgb.XGBClassifier(
            objective="multi:softprob",
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            verbosity=0,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=5,
            random_state=random_state,
            n_jobs=-1,
        ),
        "LogisticRegression": LogisticRegression(
            max_iter=2000,
            C=1.0,
            random_state=random_state,
            solver="lbfgs",
        ),
    }


def jaccard(a: list[str] | set[str], b: list[str] | set[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def prevalence_weighted_recall(cm: np.ndarray, classes: list[str]) -> dict[str, Any]:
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
    w = np.array([natural.get(c, 0.0) for c in classes], dtype=float)
    w = w / w.sum()
    recalls = np.array([
        cm[i, i] / cm[i].sum() if cm[i].sum() > 0 else 0.0 for i in range(len(classes))
    ])
    return {
        "method": "prevalence_weighted_recall_no_resampling",
        "balanced_accuracy": float(recalls.mean()),
        "prevalence_weighted_recall": float(np.sum(w * recalls)),
        "delta_pp": round((float(np.sum(w * recalls)) - float(recalls.mean())) * 100, 2),
        "per_class_recall": {c: float(r) for c, r in zip(classes, recalls)},
    }
