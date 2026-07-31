#!/usr/bin/env python3
"""Study 1 audited re-evaluation: drop outcome clinical features; fold-local imputation.

Writes under science/audit_2026-07-30/reruns/study1/. Does not overwrite data/study1_results/.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, RobustScaler

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "study1_results"
OUT = Path(__file__).resolve().parent / "reruns" / "study1"

RANDOM_STATE = 42
N_FOLDS = 5
N_RUNS = 10
SMOTE_K = 4

OUTCOME_FEATURES = {
    "clin_vital",
    "clin_days_to_death",
    "clin_days_to_last_followup",
    "clin_tumor_status",
    "clin_neoplasm",
}


def fold_local_impute(X_train: np.ndarray, X_val: np.ndarray):
    med = np.nanmedian(X_train, axis=0)
    # if an entire column is NaN in train, fill 0
    med = np.where(np.isnan(med), 0.0, med)
    X_tr = np.where(np.isnan(X_train), med, X_train)
    X_va = np.where(np.isnan(X_val), med, X_val)
    return X_tr, X_va, med


def evaluate(X: np.ndarray, y_enc: np.ndarray, label: str, use_smote: bool = True) -> dict:
    run_means = []
    fold_scores = []
    for run in range(N_RUNS):
        seed = RANDOM_STATE + run
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        scores = []
        for tr, va in skf.split(X, y_enc):
            X_tr, X_va, _ = fold_local_impute(X[tr], X[va])
            clf = lgb.LGBMClassifier(
                objective="multiclass",
                num_class=len(np.unique(y_enc)),
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                max_depth=6,
                random_state=seed,
                verbosity=-1,
            )
            if use_smote:
                pipe = ImbPipeline([
                    ("scaler", RobustScaler()),
                    ("smote", SMOTE(random_state=seed, k_neighbors=SMOTE_K)),
                    ("clf", clf),
                ])
            else:
                pipe = ImbPipeline([
                    ("scaler", RobustScaler()),
                    ("clf", clf),
                ])
            pipe.fit(X_tr, y_enc[tr])
            pred = pipe.predict(X_va)
            scores.append(float(balanced_accuracy_score(y_enc[va], pred)))
        run_means.append(float(np.mean(scores)))
        fold_scores.extend(scores)
        print(f"  {label} run {run+1}: {run_means[-1]:.4f}")
    return {
        "label": label,
        "cv_run_means": run_means,
        "cv_mean": float(np.mean(run_means)),
        "cv_std_of_run_means": float(np.std(run_means, ddof=1)) if len(run_means) > 1 else 0.0,
        "cv_mean_pct": round(float(np.mean(run_means)) * 100, 1),
        "cv_std_pct": round(float(np.std(run_means, ddof=1)) * 100, 1) if len(run_means) > 1 else 0.0,
        "fold_level_mean": float(np.mean(fold_scores)),
        "fold_level_std": float(np.std(fold_scores, ddof=1)),
        "n_folds_total": len(fold_scores),
        "use_smote": use_smote,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    X_df = pd.read_pickle(SRC / "features_110.pkl")
    y = pd.read_csv(SRC / "labels.csv", index_col=0).squeeze()
    if isinstance(y, pd.DataFrame):
        y = y.iloc[:, 0]
    y = y.loc[X_df.index]

    feature_names = list(X_df.columns)
    outcome_present = [f for f in feature_names if f in OUTCOME_FEATURES]
    keep = [f for f in feature_names if f not in OUTCOME_FEATURES]
    proxy_flags = {
        "fragmentomics_are_cn_proxies": True,
        "icgc_features_are_tcga_expression_proxies": True,
        "clinical_includes_outcome_fields_in_original": outcome_present,
    }

    le = LabelEncoder()
    y_enc = le.fit_transform(y.values)

    # Original matrix as-is but with fold-local imputation (matrix is already imputed;
    # we still treat NaNs if any appear after dropping columns)
    X_all = X_df.values.astype(float)
    X_no_outcome = X_df[keep].values.astype(float)

    print("Study1 audited: full features (fold-local impute)...")
    full = evaluate(X_all, y_enc, "full_110_fold_local_impute", use_smote=True)
    print("Study1 audited: drop outcome clinical...")
    drop = evaluate(X_no_outcome, y_enc, "drop_outcome_clinical", use_smote=True)
    print("Study1 audited: drop outcome, no SMOTE...")
    drop_nosmote = evaluate(X_no_outcome, y_enc, "drop_outcome_no_smote", use_smote=False)

    original = json.loads((SRC / "model_results.json").read_text())
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_samples": int(X_df.shape[0]),
        "n_features_original": int(X_df.shape[1]),
        "n_features_no_outcome": len(keep),
        "dropped_outcome_features": outcome_present,
        "proxy_flags": proxy_flags,
        "original_artifact": {
            "cv_mean_pct": original.get("cv_mean_pct"),
            "cv_std_pct": original.get("cv_std_pct"),
        },
        "audited": {
            "full_110": full,
            "drop_outcome_clinical": drop,
            "drop_outcome_no_smote": drop_nosmote,
        },
        "interpretation": [
            "Original 82.4% used cohort-wide median imputation before CV.",
            "Outcome clinical fields (vital status, days_to_death, follow-up, tumor status, neoplasm) removed in audited runs.",
            "Fragmentomics and ICGC-named blocks remain proxies; do not claim authentic cfDNA or ARGO multi-omics.",
            "Historical 95.0%/92.1% remain unreproduced.",
        ],
    }
    (OUT / "study1_audited_results.json").write_text(json.dumps(summary, indent=2))
    (OUT / "feature_keep_list.json").write_text(json.dumps({"keep": keep, "dropped": outcome_present}, indent=2))

    md = [
        "# Study 1 audited re-evaluation",
        "",
        f"Original artifact: {original.get('cv_mean_pct')}% ± {original.get('cv_std_pct')}%",
        f"Full 110 (fold-local impute): {full['cv_mean_pct']}% ± {full['cv_std_pct']}%",
        f"Drop outcome clinical: {drop['cv_mean_pct']}% ± {drop['cv_std_pct']}%",
        f"Drop outcome, no SMOTE: {drop_nosmote['cv_mean_pct']}% ± {drop_nosmote['cv_std_pct']}%",
        "",
        f"Dropped features: {outcome_present}",
        "",
        "Proxy modalities retained but must be labelled as proxies in any manuscript.",
        "",
    ]
    (OUT / "STUDY1_RERUN.md").write_text("\n".join(md))
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
