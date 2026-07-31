#!/usr/bin/env python3
"""Smoke / integrity tests for audited Study 1/2 artifacts.

Run from repo root:
  python3 science/audit_2026-07-30/repro/test_integrity.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
S2 = ROOT / "data" / "real_model_results"
S1 = ROOT / "data" / "study1_results"
AUDIT = Path(__file__).resolve().parents[1]


def check(name: str, cond: bool, detail: str = "") -> bool:
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))
    return cond


def main() -> int:
    ok = True

    # Study 2 matrices
    expr = pd.read_pickle(S2 / "expression_features.pkl")
    mut = pd.read_pickle(S2 / "mutation_features.pkl")
    meth = pd.read_pickle(S2 / "methylation_features.pkl")
    ok &= check("S2 expression unique index", not expr.index.duplicated().any())
    ok &= check("S2 mutation unique index", not mut.index.duplicated().any())
    ok &= check("S2 methylation unique index", not meth.index.duplicated().any())
    common = set(expr.index) & set(mut.index) & set(meth.index)
    ok &= check("S2 common multimodal n", len(common) == 1432, str(len(common)))
    ok &= check("S2 feature count", expr.shape[1] + mut.shape[1] + meth.shape[1] == 4063)

    info = json.loads((S2 / "dataset_info.json").read_text())
    ok &= check("S2 dataset_info n_features", info["n_features"] == 4063)
    ok &= check("S2 dataset_info total_samples", info["total_samples"] == 1248)
    # known metadata bug documentation
    ok &= check(
        "S2 samples_per_class metadata bug documented",
        info["samples_per_class"] == 124,
        "stored as train//8=124; true balanced size is 156/class",
    )

    # Study 1
    X = pd.read_pickle(S1 / "features_110.pkl")
    y = pd.read_csv(S1 / "labels.csv", index_col=0).squeeze()
    if isinstance(y, pd.DataFrame):
        y = y.iloc[:, 0]
    ok &= check("S1 shape", X.shape == (158, 110), str(X.shape))
    ok &= check("S1 index align", set(X.index) == set(y.index))
    man = json.loads((S1 / "canonical_patient_manifest.json").read_text())
    ok &= check("S1 manifest n", man["n_samples"] == 158)

    # No train/external overlap
    ext = pd.read_csv(S1 / "external_labels.csv", index_col=0)
    train_ids = set(man["patient_ids"])
    ext_ids = set(ext.index.astype(str))
    ok &= check("S1 train/external disjoint", len(train_ids & ext_ids) == 0, str(len(train_ids & ext_ids)))

    # Imbalance matrix ≠ Study 2
    meta = json.loads((ROOT / "data" / "real_tcga_large" / "dataset_metadata.json").read_text())
    ok &= check(
        "Imbalance matrix distinct from Study2",
        meta.get("total_features") != info["n_features"],
        f"imb={meta.get('total_features')} vs s2={info['n_features']}",
    )

    # Audit outputs exist
    ok &= check("Audit claim registry", (AUDIT / "claims" / "claim_registry.json").exists())
    ok &= check("Audit Study2 rerun", (AUDIT / "reruns" / "study2" / "leakage_aware_results.json").exists())
    ok &= check("Audit Study1 rerun", (AUDIT / "reruns" / "study1" / "study1_audited_results.json").exists())

    # Deep baselines absent from pipeline results
    mr = json.loads((S2 / "model_results.json").read_text())
    ok &= check("No MLP in Study2 results", "MLP" not in mr and "TabTransformer" not in mr)

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
