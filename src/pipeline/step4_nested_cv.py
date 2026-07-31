#!/usr/bin/env python3
"""Strict nested cross-validation for Study 2 (Tier A-strict).

Estimand: expected balanced accuracy of the procedure
  balance (locked) → outer stratified fold → train-only top-2000 variance FS
  + train-only StandardScaler → select model by inner CV (FS+scale refit inside
  each inner-train fold) → refit on outer-train → score outer-test.

Usage:
  python src/pipeline/step4_nested_cv.py
  python src/pipeline/step4_nested_cv.py --smoke
  python src/pipeline/step4_nested_cv.py --outer-folds 5 --repeats 3 --inner-folds 3
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nested_cv_utils import (  # noqa: E402
    RANDOM_STATE,
    SAMPLES_PER_CLASS,
    TOP_N,
    assemble_matrix,
    build_balanced_ids,
    fit_scaler_transform,
    jaccard,
    make_models,
    prevalence_weighted_recall,
    select_top_variance,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC = PROJECT_ROOT / "data" / "real_model_results"
OUT = PROJECT_ROOT / "data" / "real_model_results_nested_cv"
AUDIT_OUT = PROJECT_ROOT / "science" / "audit_2026-07-30" / "reruns" / "study2_nested_cv"


def _score_model_inner(
    expr, meth, mut, y_series, train_ids, n_classes, model_name, inner_folds, seed
):
    """Inner CV with FS+scaler refit on each inner-train fold."""
    y_enc = LabelEncoder().fit_transform(y_series.loc[train_ids].values)
    skf = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=seed)
    scores = []
    train_arr = np.array(train_ids)
    for inner_tr_idx, inner_va_idx in skf.split(train_arr, y_enc):
        inner_tr = train_arr[inner_tr_idx].tolist()
        inner_va = train_arr[inner_va_idx].tolist()
        genes = select_top_variance(expr, inner_tr, TOP_N)
        probes = select_top_variance(meth, inner_tr, TOP_N)
        X_tr_df = assemble_matrix(expr, meth, mut, inner_tr, genes, probes)
        X_va_df = assemble_matrix(expr, meth, mut, inner_va, genes, probes)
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
    expr, meth, mut, y_series, outer_train, outer_test, n_classes, inner_folds, seed, model_names
):
    # Assert isolation
    assert set(outer_train).isdisjoint(set(outer_test)), "outer train/test overlap"

    inner_table = {}
    for name in model_names:
        mean_s, std_s, raw = _score_model_inner(
            expr, meth, mut, y_series, outer_train, n_classes, name, inner_folds, seed
        )
        inner_table[name] = {"cv_mean": mean_s, "cv_std": std_s, "cv_scores": raw}

    champion = max(inner_table, key=lambda k: inner_table[k]["cv_mean"])

    # Refit FS+scaler+champion on full outer-train
    genes = select_top_variance(expr, outer_train, TOP_N)
    probes = select_top_variance(meth, outer_train, TOP_N)
    # Isolation: selected features come only from outer-train variance
    X_tr_df = assemble_matrix(expr, meth, mut, outer_train, genes, probes)
    X_te_df = assemble_matrix(expr, meth, mut, outer_test, genes, probes)
    X_tr, X_te, scaler = fit_scaler_transform(X_tr_df, X_te_df)
    # Scaler isolation check
    assert np.allclose(scaler.mean_, X_tr_df.values.mean(axis=0), rtol=1e-5, atol=1e-5)

    le = LabelEncoder()
    y_tr = le.fit_transform(y_series.loc[outer_train].values)
    y_te = le.transform(y_series.loc[outer_test].values)
    model = make_models(n_classes, seed)[champion]
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    ba = float(balanced_accuracy_score(y_te, pred))
    cm = confusion_matrix(y_te, pred, labels=list(range(n_classes)))
    classes = list(le.classes_)

    return {
        "champion": champion,
        "inner_table": inner_table,
        "test_balanced_accuracy": ba,
        "confusion_matrix": cm.tolist(),
        "selected_genes": genes,
        "selected_probes": probes,
        "n_features": int(X_tr_df.shape[1]),
        "train_ids": list(map(str, outer_train)),
        "test_ids": list(map(str, outer_test)),
        "predictions": {
            "patient_ids": list(map(str, outer_test)),
            "y_true": [str(x) for x in y_series.loc[outer_test].tolist()],
            "y_pred": [str(le.inverse_transform([i])[0]) for i in pred],
        },
        "prevalence_reweight": prevalence_weighted_recall(cm.astype(float), classes),
        "classes": classes,
    }


def run_nested(
    expr, meth, mut, y_series, balanced_ids, outer_folds, repeats, inner_folds, model_names, seeds
):
    le = LabelEncoder()
    y_enc_all = le.fit_transform(y_series.loc[balanced_ids].values)
    n_classes = len(le.classes_)
    ids_arr = np.array(balanced_ids)

    fold_results = []
    oof_preds = []
    gene_sets = []
    probe_sets = []

    for rep_i, seed in enumerate(seeds):
        skf = StratifiedKFold(n_splits=outer_folds, shuffle=True, random_state=seed)
        for fold_i, (tr_idx, te_idx) in enumerate(skf.split(ids_arr, y_enc_all)):
            outer_train = ids_arr[tr_idx].tolist()
            outer_test = ids_arr[te_idx].tolist()
            t0 = time.time()
            print(f"  Repeat {rep_i+1}/{len(seeds)} fold {fold_i+1}/{outer_folds}...")
            result = run_outer_fold(
                expr, meth, mut, y_series, outer_train, outer_test,
                n_classes, inner_folds, seed, model_names,
            )
            result["repeat"] = rep_i
            result["fold"] = fold_i
            result["seed"] = seed
            result["seconds"] = time.time() - t0
            print(
                f"    champion={result['champion']} "
                f"test_BA={result['test_balanced_accuracy']:.4f} "
                f"({result['seconds']:.0f}s)"
            )
            fold_results.append(result)
            oof_preds.append(result["predictions"])
            gene_sets.append(result["selected_genes"])
            probe_sets.append(result["selected_probes"])

    scores = [r["test_balanced_accuracy"] for r in fold_results]
    mean_ba = float(np.mean(scores))
    std_ba = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
    # 95% CI via normal approx on fold means
    se = std_ba / np.sqrt(len(scores)) if scores else 0.0
    ci95 = [mean_ba - 1.96 * se, mean_ba + 1.96 * se]

    # Feature stability
    gene_jac = []
    probe_jac = []
    for i in range(len(gene_sets)):
        for j in range(i + 1, len(gene_sets)):
            gene_jac.append(jaccard(gene_sets[i], gene_sets[j]))
            probe_jac.append(jaccard(probe_sets[i], probe_sets[j]))

    champion_counts = {}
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
            "gene_jaccard_mean": float(np.mean(gene_jac)) if gene_jac else None,
            "probe_jaccard_mean": float(np.mean(probe_jac)) if probe_jac else None,
            "classes": list(le.classes_),
        },
    }


def run_shuffled_control(
    expr, meth, mut, y_series, balanced_ids, outer_folds, seed, model_names, inner_folds
):
    """One-repeat nested CV with y shuffled on the full balanced cohort labels."""
    rng = np.random.RandomState(seed)
    y_shuf = y_series.loc[balanced_ids].copy()
    y_shuf[:] = rng.permutation(y_shuf.values)
    # Use a Series indexed by patient id
    y_map = pd.Series(y_shuf.values, index=balanced_ids)
    result = run_nested(
        expr, meth, mut, y_map, balanced_ids,
        outer_folds=outer_folds, repeats=1, inner_folds=inner_folds,
        model_names=model_names, seeds=[seed],
    )
    return {
        "outer_ba_mean": result["summary"]["outer_ba_mean"],
        "outer_ba_std": result["summary"]["outer_ba_std"],
        "outer_ba_scores": result["summary"]["outer_ba_scores"],
        "expected_chance": 1.0 / len(y_series.loc[balanced_ids].unique()),
    }


def parse_args():
    p = argparse.ArgumentParser(description="Study 2 nested CV (Tier A-strict)")
    p.add_argument("--smoke", action="store_true", help="2 outer folds, 1 repeat, 2 models")
    p.add_argument("--outer-folds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--inner-folds", type=int, default=3)
    p.add_argument("--skip-shuffle", action="store_true")
    p.add_argument("--seeds", type=str, default="42,43,44")
    return p.parse_args()


def main():
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    AUDIT_OUT.mkdir(parents=True, exist_ok=True)

    for req in [
        SRC / "expression_features_wide.pkl",
        SRC / "methylation_features_wide.pkl",
        SRC / "mutation_features.pkl",
        SRC / "expression_metadata.csv",
    ]:
        if not req.exists():
            raise FileNotFoundError(f"Missing {req}")

    print("Loading wide matrices...")
    expr = pd.read_pickle(SRC / "expression_features_wide.pkl")
    meth = pd.read_pickle(SRC / "methylation_features_wide.pkl")
    mut = pd.read_pickle(SRC / "mutation_features.pkl")
    meta = pd.read_csv(SRC / "expression_metadata.csv")
    patient_cancer = dict(zip(meta["patient_id"].astype(str), meta["cancer_type"].astype(str)))

    # Align indices as strings
    expr.index = expr.index.astype(str)
    meth.index = meth.index.astype(str)
    mut.index = mut.index.astype(str)

    common = sorted(set(expr.index) & set(meth.index) & set(mut.index))
    labels = pd.Series({p: patient_cancer[p] for p in common if p in patient_cancer})
    labels = labels[labels.notna()]
    balanced_ids = build_balanced_ids(labels, SAMPLES_PER_CLASS, RANDOM_STATE)
    y_series = labels.loc[balanced_ids]

    with open(OUT / "balanced_patient_ids.json", "w") as f:
        json.dump({"patient_ids": balanced_ids, "seed": RANDOM_STATE, "n_per_class": SAMPLES_PER_CLASS}, f, indent=2)

    if args.smoke:
        outer_folds, repeats, inner_folds = 2, 1, 2
        model_names = ["LogisticRegression", "RandomForest"]
        seeds = [42]
        print("SMOKE mode: 2 outer × 1 repeat × 2 models × 2 inner")
    else:
        outer_folds = args.outer_folds
        repeats = args.repeats
        inner_folds = args.inner_folds
        model_names = ["LightGBM", "XGBoost", "RandomForest", "LogisticRegression"]
        seeds = [int(x) for x in args.seeds.split(",")][:repeats]
        print(f"Full nested CV: {outer_folds} outer × {repeats} repeats × {inner_folds} inner × {len(model_names)} models")

    t0 = time.time()
    nested = run_nested(
        expr, meth, mut, y_series, balanced_ids,
        outer_folds, repeats, inner_folds, model_names, seeds,
    )

    shuffle = None
    if not args.skip_shuffle:
        print("Running shuffled-label nested control...")
        shuffle = run_shuffled_control(
            expr, meth, mut, y_series, balanced_ids,
            outer_folds=min(outer_folds, 2 if args.smoke else outer_folds),
            seed=RANDOM_STATE,
            model_names=model_names,
            inner_folds=inner_folds,
        )
        print(f"  Shuffled outer BA: {shuffle['outer_ba_mean']:.4f} (chance {shuffle['expected_chance']:.4f})")

    elapsed = time.time() - t0
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "protocol": "nested_cv_tier_a_strict_train_only_fs_scale_model_selection",
        "n_patients": len(balanced_ids),
        "outer_folds": outer_folds,
        "repeats": repeats,
        "inner_folds": inner_folds,
        "top_n_per_modality": TOP_N,
        "models": model_names,
        "seeds": seeds,
        "elapsed_seconds": elapsed,
        "smoke": bool(args.smoke),
        **nested["summary"],
        "shuffled_label_control": shuffle,
        "continuity_locked_split": {
            "note": "See data/real_model_results_leakage_free/ for single 80/20 continuity",
            "path": "data/real_model_results_leakage_free/leakage_free_summary.json",
        },
    }

    # Slim fold results for JSON (drop huge gene lists from summary file; keep separate)
    slim_folds = []
    for r in nested["fold_results"]:
        slim_folds.append({
            "repeat": r["repeat"],
            "fold": r["fold"],
            "seed": r["seed"],
            "champion": r["champion"],
            "test_balanced_accuracy": r["test_balanced_accuracy"],
            "inner_table": r["inner_table"],
            "n_features": r["n_features"],
            "seconds": r["seconds"],
            "prevalence_reweight": r["prevalence_reweight"],
            "confusion_matrix": r["confusion_matrix"],
            "train_ids": r["train_ids"],
            "test_ids": r["test_ids"],
        })

    feature_stability = {
        "gene_jaccard_mean": nested["summary"]["gene_jaccard_mean"],
        "probe_jaccard_mean": nested["summary"]["probe_jaccard_mean"],
        "per_fold_n_genes": [len(r["selected_genes"]) for r in nested["fold_results"]],
        "per_fold_n_probes": [len(r["selected_probes"]) for r in nested["fold_results"]],
    }

    with open(OUT / "nested_cv_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(OUT / "outer_fold_results.json", "w") as f:
        json.dump(slim_folds, f, indent=2)
    with open(OUT / "feature_stability.json", "w") as f:
        json.dump(feature_stability, f, indent=2)
    with open(OUT / "predictions_outer.json", "w") as f:
        json.dump(nested["oof_preds"], f, indent=2)
    if shuffle:
        with open(OUT / "shuffled_label_nested.json", "w") as f:
            json.dump(shuffle, f, indent=2)

    # Selected features for first fold only (audit)
    with open(OUT / "selected_features_fold0.json", "w") as f:
        r0 = nested["fold_results"][0]
        json.dump({"genes": r0["selected_genes"], "probes": r0["selected_probes"]}, f)

    md = [
        "# Study 2 nested CV (Tier A-strict)",
        "",
        f"Outer BA: **{summary['outer_ba_mean']*100:.2f}% ± {summary['outer_ba_std']*100:.2f}%** "
        f"(95% CI {summary['outer_ba_ci95'][0]*100:.2f}–{summary['outer_ba_ci95'][1]*100:.2f}%)",
        f"Protocol: {outer_folds} outer × {repeats} repeats; inner {inner_folds}-fold model selection;",
        "train-only top-2000 variance FS + StandardScaler refit inside every inner-train fold.",
        f"Champion counts: {summary['champion_counts']}",
        f"Gene Jaccard mean: {summary['gene_jaccard_mean']}",
        f"Probe Jaccard mean: {summary['probe_jaccard_mean']}",
        "",
        "| Repeat | Fold | Champion | Test BA |",
        "|-------:|-----:|----------|--------:|",
    ]
    for r in slim_folds:
        md.append(
            f"| {r['repeat']} | {r['fold']} | {r['champion']} | {r['test_balanced_accuracy']:.4f} |"
        )
    if shuffle:
        md += [
            "",
            f"Shuffled-label nested BA: {shuffle['outer_ba_mean']:.4f} "
            f"(chance {shuffle['expected_chance']:.4f})",
        ]
    (OUT / "STUDY2_NESTED_CV.md").write_text("\n".join(md) + "\n")

    for name in [
        "nested_cv_summary.json",
        "outer_fold_results.json",
        "feature_stability.json",
        "predictions_outer.json",
        "balanced_patient_ids.json",
        "STUDY2_NESTED_CV.md",
    ]:
        src = OUT / name
        if src.exists():
            (AUDIT_OUT / name).write_text(src.read_text())
    if shuffle:
        (AUDIT_OUT / "shuffled_label_nested.json").write_text(
            (OUT / "shuffled_label_nested.json").read_text()
        )

    print("Wrote", OUT)
    print(
        f"Nested outer BA: {summary['outer_ba_mean']:.4f} ± {summary['outer_ba_std']:.4f} "
        f"({elapsed/60:.1f} min)"
    )


if __name__ == "__main__":
    main()
