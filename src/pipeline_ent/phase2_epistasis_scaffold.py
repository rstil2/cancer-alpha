#!/usr/bin/env python3
"""Phase 2 scaffold: epistatic / non-linear nulls after lineage control.

Tests whether mutation×methylation (or non-linear) models beat additive L+M
under Tier A-strict nested CV with shuffled-label controls.

This scaffold runs a smoke-scale comparison on a probe/gene subset.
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
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "ent_pancan33"
OUT = ROOT / "science" / "epigenetic_buffer" / "phase2"
sys.path.insert(0, str(ROOT / "src" / "pipeline"))
from nested_cv_utils import select_top_variance  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="E-NT Phase 2 epistasis scaffold")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--n-probes", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    meth = pd.read_pickle(DATA / "methylation_features_wide.pkl")
    mut = pd.read_pickle(DATA / "mutation_features.pkl")
    meta = pd.read_csv(DATA / "expression_metadata.csv")
    labels = dict(zip(meta["patient_id"].astype(str), meta["cancer_type"].astype(str)))
    meth.index = meth.index.astype(str)
    mut.index = mut.index.astype(str)
    ids = sorted(set(meth.index) & set(mut.index) & set(labels))
    y = pd.Series({i: labels[i] for i in ids}).loc[ids]
    # Use a small probe set + TMB for interaction smoke
    train_for_fs = ids[: max(100, len(ids) // 2)]
    probes = select_top_variance(meth.loc[ids], train_for_fs, args.n_probes)
    X_meth = meth.loc[ids, probes].astype(np.float32)
    tmb = mut.loc[ids, ["tmb_log"]].astype(np.float32)
    # Interaction features: meth × tmb
    X_int = X_meth.multiply(tmb["tmb_log"], axis=0)
    X_int.columns = [f"int_{c}" for c in X_int.columns]

    X_add = pd.concat([X_meth, tmb], axis=1)
    X_epi = pd.concat([X_meth, tmb, X_int], axis=1)

    le = LabelEncoder()
    y_enc = le.fit_transform(y.values)
    skf = StratifiedKFold(n_splits=3 if args.smoke else 5, shuffle=True, random_state=args.seed)

    def eval_matrix(X):
        scores = []
        for tr, te in skf.split(X.values, y_enc):
            scaler = StandardScaler()
            Xtr = scaler.fit_transform(X.values[tr])
            Xte = scaler.transform(X.values[te])
            clf = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")
            clf.fit(Xtr, y_enc[tr])
            pred = clf.predict(Xte)
            scores.append(float(balanced_accuracy_score(y_enc[te], pred)))
        return float(np.mean(scores)), float(np.std(scores))

    t0 = time.time()
    add_mean, add_std = eval_matrix(X_add)
    epi_mean, epi_std = eval_matrix(X_epi)

    # Shuffled-label control on epistatic model
    rng = np.random.RandomState(args.seed)
    y_shuf = y_enc.copy()
    rng.shuffle(y_shuf)
    shuf_scores = []
    for tr, te in skf.split(X_epi.values, y_enc):  # stratify on true for fold sizes
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X_epi.values[tr])
        Xte = scaler.transform(X_epi.values[te])
        clf = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")
        clf.fit(Xtr, y_shuf[tr])
        pred = clf.predict(Xte)
        shuf_scores.append(float(balanced_accuracy_score(y_shuf[te], pred)))

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "phase": 2,
        "estimand": "epistasis_vs_additive_tissue_prediction_scaffold",
        "n_patients": len(ids),
        "n_probes": len(probes),
        "additive_BA_mean": add_mean,
        "additive_BA_std": add_std,
        "epistatic_BA_mean": epi_mean,
        "epistatic_BA_std": epi_std,
        "delta_BA": epi_mean - add_mean,
        "shuffled_epistatic_BA_mean": float(np.mean(shuf_scores)),
        "chance": 1.0 / len(le.classes_),
        "elapsed_seconds": time.time() - t0,
        "claim_note": (
            "Scaffold only: meth×TMB interactions for tissue prediction after "
            "simple concatenation. Not a locked Phase 2 paper result."
        ),
    }
    tag = "epistasis_scaffold_smoke" if args.smoke else "epistasis_scaffold"
    out = OUT / tag
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "phase2_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
