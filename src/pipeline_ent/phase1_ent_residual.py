#!/usr/bin/env python3
"""Phase 1 E-NT residual / neutrality engine.

Estimand: per-probe methylation variance decomposition
  Δβ ≈ L(cancer type) + M(TMB[/CNV]) + ε
plus partition-confined lineage R² permutations and residual candidate sets.

Purity term T omitted until ABSOLUTE/CPE table is available.

Usage:
  python src/pipeline_ent/phase1_ent_residual.py --smoke
  python src/pipeline_ent/phase1_ent_residual.py
  python src/pipeline_ent/phase1_ent_residual.py --with-cnv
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ent_null import (  # noqa: E402
    candidate_sets,
    run_lineage_r2_permutations,
    variance_decomposition,
)

DATA = ROOT / "data" / "ent_pancan33"
OUT_ROOT = ROOT / "science" / "epigenetic_buffer" / "phase1"

SOMATIC_MUT = ["tmb_log", "tmb_nonsynonymous", "driver_gene_count"]
SOMATIC_CNV = [
    "cnv_mean_abs_segment_mean",
    "cnv_amp_burden",
    "cnv_del_burden",
    "cnv_n_segments",
]
PURITY_PATHS = [
    DATA / "purity_estimates_normalized.csv",
    DATA / "expression_metadata_with_purity.csv",
]


def parse_args():
    p = argparse.ArgumentParser(description="E-NT Phase 1 residual neutrality")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--data-dir", type=Path, default=DATA)
    p.add_argument("--with-cnv", action="store_true")
    p.add_argument("--with-purity", action="store_true", help="Include ABSOLUTE purity as term T")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--n-permutations", type=int, default=50)
    p.add_argument("--n-probes", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-permutations", action="store_true")
    return p.parse_args()


def load_purity(data_dir: Path) -> pd.Series | None:
    for path in [
        data_dir / "purity_estimates_normalized.csv",
        data_dir / "expression_metadata_with_purity.csv",
    ]:
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if "purity" not in df.columns or "patient_id" not in df.columns:
            continue
        s = pd.Series(
            pd.to_numeric(df["purity"], errors="coerce").values,
            index=df["patient_id"].astype(str).values,
            name="purity",
        ).dropna()
        s = s[~s.index.duplicated(keep="first")]
        return s
    return None


def load_cohort(data_dir: Path, with_cnv: bool, with_purity: bool):
    meth = pd.read_pickle(data_dir / "methylation_features_wide.pkl")
    mut = pd.read_pickle(data_dir / "mutation_features.pkl")
    meta = pd.read_csv(data_dir / "expression_metadata.csv")
    labels = dict(zip(meta["patient_id"].astype(str), meta["cancer_type"].astype(str)))

    meth.index = meth.index.astype(str)
    mut.index = mut.index.astype(str)

    ids = sorted(set(meth.index) & set(mut.index) & set(labels))
    somatic_cols = [c for c in SOMATIC_MUT if c in mut.columns]
    somatic = mut.loc[ids, somatic_cols].astype(np.float32)

    if with_cnv:
        cnv = pd.read_pickle(data_dir / "cnv_features.pkl")
        cnv.index = cnv.index.astype(str)
        ids = sorted(set(ids) & set(cnv.index))
        ccols = [c for c in SOMATIC_CNV if c in cnv.columns]
        somatic = pd.concat(
            [mut.loc[ids, somatic_cols], cnv.loc[ids, ccols]],
            axis=1,
        ).astype(np.float32)

    if with_purity:
        purity = load_purity(data_dir)
        if purity is None:
            raise FileNotFoundError("Requested --with-purity but no purity table found")
        ids = sorted(set(ids) & set(purity.index))
        somatic = somatic.loc[ids].copy()
        somatic["purity"] = purity.loc[ids].astype(np.float32).values

    types = pd.Series({i: labels[i] for i in ids}, name="cancer_type").loc[ids]
    Y_df = meth.loc[ids].astype(np.float32)
    return ids, types, Y_df, somatic


def main():
    args = parse_args()
    parts = ["ent_residual_mut"]
    if args.with_cnv:
        parts = ["ent_residual_mutcnv"]
    if args.with_purity:
        parts[0] = parts[0] + "_purity"
    tag = parts[0]
    if args.smoke:
        tag += "_smoke"
    out = OUT_ROOT / tag
    out.mkdir(parents=True, exist_ok=True)

    print("Loading cohort...", flush=True)
    ids, types, Y_df, somatic = load_cohort(args.data_dir, args.with_cnv, args.with_purity)
    print(
        f"  n={len(ids)} patients | types={types.nunique()} | "
        f"probes={Y_df.shape[1]} | covariates={list(somatic.columns)}",
        flush=True,
    )

    if args.smoke:
        n_probes = args.n_probes or 400
        n_folds = min(args.n_folds, 2)
        n_perms = min(args.n_permutations, 10)
    else:
        n_probes = args.n_probes or Y_df.shape[1]
        n_folds = args.n_folds
        n_perms = args.n_permutations

    rng = np.random.RandomState(args.seed)
    if n_probes < Y_df.shape[1]:
        cols = list(Y_df.columns[rng.choice(Y_df.shape[1], size=n_probes, replace=False)])
        Y_df = Y_df.loc[:, cols]
    probe_names = list(map(str, Y_df.columns))
    Y = Y_df.values.astype(np.float64)

    t0 = time.time()
    print("Full-sample variance decomposition...", flush=True)
    purity_series = None
    somatic_for_decomp = somatic
    if "purity" in somatic.columns:
        purity_series = somatic["purity"]
        somatic_for_decomp = somatic.drop(columns=["purity"])
        if somatic_for_decomp.shape[1] == 0:
            somatic_for_decomp = None
    decomp = variance_decomposition(Y, types, somatic_for_decomp, purity=purity_series)
    decomp_summary = {
        "mean_frac_lineage": float(np.mean(decomp["frac_lineage"])),
        "mean_frac_somatic": float(np.mean(decomp["frac_somatic"])),
        "mean_frac_purity": float(np.mean(decomp["frac_purity"])),
        "mean_frac_residual": float(np.mean(decomp["frac_residual"])),
        "median_frac_lineage": float(np.median(decomp["frac_lineage"])),
        "median_frac_somatic": float(np.median(decomp["frac_somatic"])),
        "median_frac_purity": float(np.median(decomp["frac_purity"])),
        "median_frac_residual": float(np.median(decomp["frac_residual"])),
    }
    print(json.dumps(decomp_summary, indent=2), flush=True)

    lin_perm = None
    if not args.skip_permutations:
        print(
            f"Partition-confined lineage R² permutations "
            f"({n_folds} folds × {n_perms} perms)...",
            flush=True,
        )
        lin_perm = run_lineage_r2_permutations(
            Y, types, n_folds=n_folds, n_permutations=n_perms, seed=args.seed
        )
        print(
            f"  Lineage-significant probes (BH q<0.1): "
            f"{lin_perm['n_lineage_sig_q01']} / {len(probe_names)} "
            f"({100*lin_perm['frac_lineage_sig_q01']:.1f}%)",
            flush=True,
        )

    cands = candidate_sets(
        decomp["frac_lineage"],
        decomp["frac_residual"],
        lin_perm["q_lineage"] if lin_perm else None,
    )
    print(
        f"  Residual candidates: {cands['n_residual_candidates']} "
        f"({100*cands['frac_residual_candidates']:.1f}%) | "
        f"lineage-dominated: {cands['n_lineage_dominated']} "
        f"({100*cands['frac_lineage_dominated']:.1f}%)",
        flush=True,
    )

    elapsed = time.time() - t0
    probe_table = pd.DataFrame(
        {
            "probe": probe_names,
            "frac_lineage": decomp["frac_lineage"],
            "frac_somatic": decomp["frac_somatic"],
            "frac_purity": decomp["frac_purity"],
            "frac_residual": decomp["frac_residual"],
            "r2_lineage": decomp["r2_lineage"],
            "r2_lineage_somatic": decomp["r2_lineage_somatic"],
            "r2_full": decomp["r2_full"],
            "high_residual": cands["high_residual_mask"],
            "lineage_dominated": cands["lineage_dominated_mask"],
            "residual_candidate": cands["residual_candidate_mask"],
        }
    )
    if lin_perm is not None:
        probe_table["r2_lineage_test"] = lin_perm["obs_r2_lineage_test"]
        probe_table["p_lineage"] = lin_perm["p_lineage"]
        probe_table["q_lineage"] = lin_perm["q_lineage"]

    probe_table.to_csv(out / "probe_ent_results.csv", index=False)
    probe_table.loc[probe_table["residual_candidate"]].to_csv(
        out / "residual_candidate_probes.csv", index=False
    )

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "phase": 1,
        "estimand": "ent_null_variance_decomposition_and_lineage_perm",
        "data_dir": str(args.data_dir),
        "cohort": (
            "expr_meth_mut_cnv_purity"
            if args.with_cnv and args.with_purity
            else "expr_meth_mut_purity"
            if args.with_purity
            else "expr_meth_mut_cnv"
            if args.with_cnv
            else "expr_meth_mut"
        ),
        "n_patients": len(ids),
        "n_types": int(types.nunique()),
        "n_probes": len(probe_names),
        "somatic_covariates": list(somatic.columns),
        "purity_included": bool(args.with_purity),
        "smoke": bool(args.smoke),
        "n_folds": n_folds if lin_perm else None,
        "n_permutations": n_perms if lin_perm else None,
        "elapsed_seconds": elapsed,
        "variance_decomposition_mean": decomp_summary,
        "lineage_permutation": {
            "n_lineage_sig_q01": lin_perm["n_lineage_sig_q01"],
            "frac_lineage_sig_q01": lin_perm["frac_lineage_sig_q01"],
        }
        if lin_perm
        else None,
        "candidate_sets": {
            "high_residual_cutoff": cands["high_residual_cutoff"],
            "lineage_dominated_cutoff": cands["lineage_dominated_cutoff"],
            "n_high_residual": cands["n_high_residual"],
            "frac_high_residual": cands["frac_high_residual"],
            "n_lineage_dominated": cands["n_lineage_dominated"],
            "frac_lineage_dominated": cands["frac_lineage_dominated"],
            "n_residual_candidates": cands["n_residual_candidates"],
            "frac_residual_candidates": cands["frac_residual_candidates"],
        },
        "claim_note": (
            "Mean variance fractions are probe-level R² decompositions, NOT classification BA. "
            "The ~93–98% lineage figures from Phase 1 nested CV are tissue-prediction ceilings, "
            "a different estimand. Purity term T not included. Residual candidates are not "
            "DepMap-validated drivers and must not be reported as the brief's <10% claim yet."
        ),
    }
    with open(out / "ent_residual_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    md = [
        "# E-NT Phase 1 — variance decomposition & residual candidates",
        "",
        f"Cohort: **{summary['cohort']}** | n={len(ids)} | types={types.nunique()} | probes={len(probe_names)}",
        "",
        "## Mean variance fractions (full-sample R²)",
        "",
        f"- Lineage (L): **{100*decomp_summary['mean_frac_lineage']:.1f}%**",
        f"- Somatic incremental (M): **{100*decomp_summary['mean_frac_somatic']:.1f}%**",
        f"- Purity incremental (T): **{100*decomp_summary['mean_frac_purity']:.1f}%**",
        f"- Residual (ε): **{100*decomp_summary['mean_frac_residual']:.1f}%**",
        "",
        "> These are methylation-variance R² shares, not tissue-classification accuracy.",
        "",
    ]
    if lin_perm:
        md += [
            "## Lineage R² permutations (BH q<0.1)",
            "",
            f"- Significant lineage probes: **{lin_perm['n_lineage_sig_q01']} / {len(probe_names)} "
            f"({100*lin_perm['frac_lineage_sig_q01']:.1f}%)**",
            "",
            "## Candidate sets",
            "",
            f"- Lineage-dominated (≥ q{0.7}): **{cands['n_lineage_dominated']}**",
            f"- High-residual (≥ q{0.9}) ∩ lineage-significant: **{cands['n_residual_candidates']}**",
            "",
            f"Purity included: {bool(args.with_purity)}. Not a final paper claim.",
            "",
        ]
    (out / "ENT_RESIDUAL.md").write_text("\n".join(md) + "\n")
    with open(out / "patient_ids.json", "w") as f:
        json.dump({"patient_ids": ids, "class_counts": types.value_counts().to_dict()}, f)

    print(f"Wrote {out} ({elapsed/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
