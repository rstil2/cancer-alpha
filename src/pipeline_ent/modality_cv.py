#!/usr/bin/env python3
"""Modality-agnostic Tier A-strict nested CV for E-NT Phase 1.

Estimand: expected balanced accuracy of
  balance → outer stratified fold → train-only top-N variance FS
  + train-only StandardScaler → inner-CV model selection (FS+scale refit
  each inner-train fold) → refit outer-train → score outer-test.

Unlike Study 2's expr+meth+mut assembler, this accepts an ordered list of
modality matrices (e.g. methylation-only for lineage upper bound).
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    category=UserWarning,
)

PIPELINE_DIR = Path(__file__).resolve().parents[1] / "pipeline"
sys.path.insert(0, str(PIPELINE_DIR))
from nested_cv_utils import (  # noqa: E402
    RANDOM_STATE,
    TOP_N,
    fit_scaler_transform,
    jaccard,
    make_models,
    select_top_variance,
)


def assemble_modalities(
    modalities: list[tuple[str, pd.DataFrame, list[str]]],
    patient_ids,
) -> pd.DataFrame:
    """Concatenate selected columns from each modality with prefixed names."""
    ids = list(map(str, patient_ids))
    blocks = []
    for prefix, df, cols in modalities:
        block = df.loc[ids, cols].astype(np.float32).copy()
        block.columns = [f"{prefix}{c}" for c in block.columns]
        blocks.append(block)
    return pd.concat(blocks, axis=1)


def select_modality_features(
    modality_frames: list[tuple[str, pd.DataFrame]],
    train_ids,
    top_n: int = TOP_N,
) -> list[tuple[str, pd.DataFrame, list[str]]]:
    selected = []
    for prefix, df in modality_frames:
        n = min(top_n, df.shape[1])
        cols = select_top_variance(df, train_ids, n)
        selected.append((prefix, df, cols))
    return selected


def _score_model_inner(
    modality_frames: list[tuple[str, pd.DataFrame]],
    y_series: pd.Series,
    train_ids,
    n_classes: int,
    model_name: str,
    inner_folds: int,
    seed: int,
    top_n: int,
) -> tuple[float, float, list[float]]:
    y_enc = LabelEncoder().fit_transform(y_series.loc[train_ids].values)
    skf = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=seed)
    scores: list[float] = []
    train_arr = np.array(train_ids)
    for inner_tr_idx, inner_va_idx in skf.split(train_arr, y_enc):
        inner_tr = train_arr[inner_tr_idx].tolist()
        inner_va = train_arr[inner_va_idx].tolist()
        mods = select_modality_features(modality_frames, inner_tr, top_n)
        X_tr_df = assemble_modalities(mods, inner_tr)
        X_va_df = assemble_modalities(mods, inner_va)
        X_tr, X_va, _ = fit_scaler_transform(X_tr_df, X_va_df)
        le = LabelEncoder()
        y_tr = le.fit_transform(y_series.loc[inner_tr].values)
        y_va = le.transform(y_series.loc[inner_va].values)
        model = make_models(n_classes, seed)[model_name]
        model.fit(X_tr, y_tr)
        pred = model.predict(X_va)
        scores.append(float(balanced_accuracy_score(y_va, pred)))
    return float(np.mean(scores)), float(np.std(scores)), scores


def run_outer_fold(
    modality_frames: list[tuple[str, pd.DataFrame]],
    y_series: pd.Series,
    outer_train,
    outer_test,
    n_classes: int,
    inner_folds: int,
    seed: int,
    model_names: list[str],
    top_n: int,
) -> dict[str, Any]:
    assert set(outer_train).isdisjoint(set(outer_test)), "outer train/test overlap"

    inner_table: dict[str, Any] = {}
    for name in model_names:
        mean_s, std_s, raw = _score_model_inner(
            modality_frames, y_series, outer_train, n_classes, name, inner_folds, seed, top_n
        )
        inner_table[name] = {"cv_mean": mean_s, "cv_std": std_s, "cv_scores": raw}

    champion = max(inner_table, key=lambda k: inner_table[k]["cv_mean"])
    mods = select_modality_features(modality_frames, outer_train, top_n)
    X_tr_df = assemble_modalities(mods, outer_train)
    X_te_df = assemble_modalities(mods, outer_test)
    X_tr, X_te, scaler = fit_scaler_transform(X_tr_df, X_te_df)
    assert np.allclose(scaler.mean_, X_tr_df.values.mean(axis=0), rtol=1e-5, atol=1e-5)

    le = LabelEncoder()
    y_tr = le.fit_transform(y_series.loc[outer_train].values)
    y_te = le.transform(y_series.loc[outer_test].values)
    model = make_models(n_classes, seed)[champion]
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    ba = float(balanced_accuracy_score(y_te, pred))
    cm = confusion_matrix(y_te, pred, labels=list(range(n_classes)))

    feature_sets = {prefix.rstrip("_"): cols for prefix, _, cols in mods}
    return {
        "champion": champion,
        "inner_table": inner_table,
        "test_balanced_accuracy": ba,
        "confusion_matrix": cm.tolist(),
        "feature_sets": feature_sets,
        "n_features": int(X_tr_df.shape[1]),
        "train_ids": list(map(str, outer_train)),
        "test_ids": list(map(str, outer_test)),
        "predictions": {
            "patient_ids": list(map(str, outer_test)),
            "y_true": [str(x) for x in y_series.loc[outer_test].tolist()],
            "y_pred": [str(le.inverse_transform([i])[0]) for i in pred],
        },
        "classes": list(le.classes_),
    }


def run_nested(
    modality_frames: list[tuple[str, pd.DataFrame]],
    y_series: pd.Series,
    balanced_ids: list[str],
    outer_folds: int,
    repeats: int,
    inner_folds: int,
    model_names: list[str],
    seeds: list[int],
    top_n: int = TOP_N,
) -> dict[str, Any]:
    le = LabelEncoder()
    y_enc_all = le.fit_transform(y_series.loc[balanced_ids].values)
    n_classes = len(le.classes_)
    ids_arr = np.array(balanced_ids)

    fold_results = []
    oof_preds = []
    feature_set_lists: dict[str, list[list[str]]] = {}

    for rep_i, seed in enumerate(seeds):
        skf = StratifiedKFold(n_splits=outer_folds, shuffle=True, random_state=seed)
        for fold_i, (tr_idx, te_idx) in enumerate(skf.split(ids_arr, y_enc_all)):
            outer_train = ids_arr[tr_idx].tolist()
            outer_test = ids_arr[te_idx].tolist()
            t0 = time.time()
            print(
                f"  Repeat {rep_i + 1}/{len(seeds)} fold {fold_i + 1}/{outer_folds}...",
                flush=True,
            )
            result = run_outer_fold(
                modality_frames,
                y_series,
                outer_train,
                outer_test,
                n_classes,
                inner_folds,
                seed,
                model_names,
                top_n,
            )
            result["repeat"] = rep_i
            result["fold"] = fold_i
            result["seed"] = seed
            result["seconds"] = time.time() - t0
            print(
                f"    champion={result['champion']} "
                f"test_BA={result['test_balanced_accuracy']:.4f} "
                f"({result['seconds']:.0f}s)",
                flush=True,
            )
            fold_results.append(result)
            oof_preds.append(result["predictions"])
            for mod_name, cols in result["feature_sets"].items():
                feature_set_lists.setdefault(mod_name, []).append(cols)

    scores = [r["test_balanced_accuracy"] for r in fold_results]
    mean_ba = float(np.mean(scores))
    std_ba = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
    se = std_ba / np.sqrt(len(scores)) if scores else 0.0
    ci95 = [mean_ba - 1.96 * se, mean_ba + 1.96 * se]

    stability = {}
    for mod_name, sets in feature_set_lists.items():
        pairs = []
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                pairs.append(jaccard(sets[i], sets[j]))
        stability[f"{mod_name}_jaccard_mean"] = float(np.mean(pairs)) if pairs else None

    champion_counts: dict[str, int] = {}
    for r in fold_results:
        champion_counts[r["champion"]] = champion_counts.get(r["champion"], 0) + 1

    return {
        "fold_results": fold_results,
        "oof_preds": oof_preds,
        "summary": {
            "n_outer_scores": len(scores),
            "outer_ba_mean": mean_ba,
            "outer_ba_std": std_ba,
            "outer_ba_ci95": [float(ci95[0]), float(ci95[1])],
            "outer_ba_scores": scores,
            "champion_counts": champion_counts,
            "feature_stability": stability,
            "classes": list(le.classes_),
            "random_state_note": RANDOM_STATE,
        },
    }


def run_shuffled_control(
    modality_frames: list[tuple[str, pd.DataFrame]],
    y_series: pd.Series,
    balanced_ids: list[str],
    outer_folds: int,
    seed: int,
    model_names: list[str],
    inner_folds: int,
    top_n: int = TOP_N,
) -> dict[str, Any]:
    rng = np.random.RandomState(seed)
    y_shuf = y_series.loc[balanced_ids].copy()
    y_shuf[:] = rng.permutation(y_shuf.values)
    y_map = pd.Series(y_shuf.values, index=balanced_ids)
    result = run_nested(
        modality_frames,
        y_map,
        balanced_ids,
        outer_folds=outer_folds,
        repeats=1,
        inner_folds=inner_folds,
        model_names=model_names,
        seeds=[seed],
        top_n=top_n,
    )
    return {
        "outer_ba_mean": result["summary"]["outer_ba_mean"],
        "outer_ba_std": result["summary"]["outer_ba_std"],
        "outer_ba_scores": result["summary"]["outer_ba_scores"],
        "expected_chance": 1.0 / len(y_series.loc[balanced_ids].unique()),
    }
