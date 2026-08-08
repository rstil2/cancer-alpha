#!/usr/bin/env python3
"""Partition-confined residual FDR / CV residual shares (secondary neutrality axis).

Fits L+M+T on train, scores test residual fraction; compares to type-label
permutations. Among probes (and TN-DMR universe), reports FDR for
'real lineage absorbs residual vs permuted types'.

Also writes mean CV residual shares (descriptive).

See science/epigenetic_buffer/NEUTRALITY_ESTIMAND.md.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ent_null import (  # noqa: E402
    _align_type_design,
    _bh_fdr,
    _fit_multiresponse,
    build_design,
    r2_from_resid,
)

DATA = ROOT / "data" / "ent_pancan33"
OUT = ROOT / "science" / "epigenetic_buffer" / "phase1" / "neutrality_fdr"
TN_DMR = ROOT / "science" / "epigenetic_buffer" / "phase1" / "tn_dmr" / "tn_dmr_probe_ids.txt"
SOMATIC_MUT = ["tmb_log", "tmb_nonsynonymous", "driver_gene_count"]


def load_cohort(data_dir: Path, n_probes: int | None, seed: int):
    meth = pickle.load(open(data_dir / "methylation_features_wide.pkl", "rb"))
    meta = pd.read_csv(data_dir / "methylation_metadata.csv")
    meta["patient_id"] = meta["patient_id"].astype(str)
    meth.index = meth.index.astype(str)
    meta = meta.drop_duplicates("patient_id").set_index("patient_id")
    mut = pickle.load(open(data_dir / "mutation_features.pkl", "rb"))
    if not isinstance(mut, pd.DataFrame):
        mut = pd.DataFrame(mut)
    mut.index = mut.index.astype(str)
    pur = pd.read_csv(data_dir / "purity_estimates_normalized.csv")
    pur["patient_id"] = pur["patient_id"].astype(str)
    pur = pur.drop_duplicates("patient_id").set_index("patient_id")["purity"]

    shared = meth.index.intersection(meta.index).intersection(mut.index).intersection(pur.dropna().index)
    shared = shared.sort_values()
    meth = meth.loc[shared]
    meta = meta.loc[shared]
    mut = mut.loc[shared]
    pur = pur.loc[shared]
    probes = [c for c in meth.columns if str(c).startswith("cg")]
    if n_probes is not None:
        rng = np.random.RandomState(seed)
        probes = list(rng.choice(probes, size=min(n_probes, len(probes)), replace=False))
    Y = meth[probes].to_numpy(dtype=np.float64)
    types = meta["cancer_type"].astype(str)
    somatic = mut[SOMATIC_MUT].astype(float)
    return Y, types, somatic, pur.astype(float), probes


def _design_train_test(
    types_tr, types_te, som_tr, som_te, pur_tr, pur_te
):
    # type alignment
    X_tr_t, X_te_t = _align_type_design(types_tr, types_te)
    # somatic + purity standardized on train
    som_tr = som_tr.astype(float).copy()
    som_te = som_te.astype(float).copy()
    mu = som_tr.mean(axis=0)
    sd = som_tr.std(axis=0).replace(0.0, 1.0)
    som_tr = (som_tr - mu) / sd
    som_te = (som_te - mu) / sd
    p_mu, p_sd = float(pur_tr.mean()), float(pur_tr.std() or 1.0)
    pur_tr_z = ((pur_tr - p_mu) / p_sd).to_numpy().reshape(-1, 1)
    pur_te_z = ((pur_te - p_mu) / p_sd).to_numpy().reshape(-1, 1)
    X_tr = np.concatenate([X_tr_t, som_tr.values, pur_tr_z], axis=1)
    X_te = np.concatenate([X_te_t, som_te.values, pur_te_z], axis=1)
    return X_tr, X_te


def main():
    ap = argparse.ArgumentParser(description="Residual FDR / CV residual shares")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--n-permutations", type=int, default=200)
    ap.add_argument("--n-probes", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--output-dir", type=Path, default=OUT)
    args = ap.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    n_probes = 500 if args.smoke else args.n_probes
    n_perm = 20 if args.smoke else args.n_permutations
    print("Loading mut+purity cohort...", flush=True)
    Y, types, somatic, purity, probes = load_cohort(DATA, n_probes, args.seed)
    print(f"  n={len(types)} probes={len(probes)} perms={n_perm}", flush=True)

    dmr = set(TN_DMR.read_text().split()) if TN_DMR.exists() else set()
    dmr_mask = np.array([p in dmr for p in probes], dtype=bool)

    rng = np.random.RandomState(args.seed)
    y_enc = types.astype(str).values
    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    n_p = Y.shape[1]
    obs_resid = np.zeros((args.n_folds, n_p), dtype=np.float64)
    obs_r2 = np.zeros((args.n_folds, n_p), dtype=np.float64)
    null_resid = np.zeros((args.n_folds, n_perm, n_p), dtype=np.float64)

    idx_all = np.arange(Y.shape[0])
    for fold_i, (tr, te) in enumerate(skf.split(idx_all, y_enc)):
        types_tr, types_te = types.iloc[tr], types.iloc[te]
        som_tr, som_te = somatic.iloc[tr], somatic.iloc[te]
        pur_tr, pur_te = purity.iloc[tr], purity.iloc[te]
        Y_tr, Y_te = Y[tr], Y[te]
        X_tr, X_te = _design_train_test(types_tr, types_te, som_tr, som_te, pur_tr, pur_te)
        beta, _ = _fit_multiresponse(X_tr, Y_tr)
        resid_te = Y_te - X_te @ beta
        r2 = r2_from_resid(Y_te, resid_te)
        obs_r2[fold_i] = r2
        obs_resid[fold_i] = np.clip(1.0 - r2, 0.0, 1.0)

        for p in range(n_perm):
            shuffled = types_tr.copy()
            shuffled[:] = rng.permutation(shuffled.values)
            X_tr_p, X_te_p = _design_train_test(
                shuffled, types_te, som_tr, som_te, pur_tr, pur_te
            )
            beta_p, _ = _fit_multiresponse(X_tr_p, Y_tr)
            resid_p = Y_te - X_te_p @ beta_p
            r2_p = r2_from_resid(Y_te, resid_p)
            null_resid[fold_i, p] = np.clip(1.0 - r2_p, 0.0, 1.0)
        print(f"  Fold {fold_i+1}/{args.n_folds} done", flush=True)

    obs_mean = obs_resid.mean(axis=0)
    r2_mean = obs_r2.mean(axis=0)
    null_flat = null_resid.reshape(-1, n_p)
    # Explained by real lineage: observed residual smaller than null
    # p_emp = fraction of null with resid <= obs (low = significantly absorbed)
    p_absorbed = (np.sum(null_flat <= obs_mean[None, :], axis=0) + 1.0) / (
        null_flat.shape[0] + 1.0
    )
    q_absorbed = _bh_fdr(p_absorbed)
    # Non-absorbed / residual-non-neutral at FDR 0.1: fail to show absorption
    # Also report probes with high residual among DMR universe
    sig_absorbed = q_absorbed < 0.1
    non_absorbed = ~sig_absorbed

    probe_df = pd.DataFrame(
        {
            "probe": probes,
            "cv_r2_full": r2_mean,
            "cv_frac_residual": obs_mean,
            "p_absorbed_vs_type_perm": p_absorbed,
            "q_absorbed_vs_type_perm": q_absorbed,
            "sig_absorbed_q01": sig_absorbed,
            "in_tn_dmr_universe": dmr_mask,
        }
    )
    probe_df.to_csv(out / "probe_neutrality_fdr.csv", index=False)

    def summarize(mask: np.ndarray, label: str) -> dict:
        m = mask
        if m.sum() == 0:
            return {"label": label, "n": 0}
        return {
            "label": label,
            "n": int(m.sum()),
            "mean_cv_frac_residual": float(obs_mean[m].mean()),
            "median_cv_frac_residual": float(np.median(obs_mean[m])),
            "n_sig_absorbed_q01": int(sig_absorbed[m].sum()),
            "frac_sig_absorbed_q01": float(sig_absorbed[m].mean()),
            "n_non_absorbed_q01": int(non_absorbed[m].sum()),
            "frac_non_absorbed_q01": float(non_absorbed[m].mean()),
        }

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "estimand": "partition_confined_residual_vs_type_permutation",
        "n_patients": int(len(types)),
        "n_probes": int(len(probes)),
        "n_folds": args.n_folds,
        "n_permutations": n_perm,
        "smoke": bool(args.smoke),
        "all_probes": summarize(np.ones(n_p, dtype=bool), "all_probes"),
        "tn_dmr_universe": summarize(dmr_mask, "tn_dmr_universe"),
        "note": (
            "q_absorbed: BH FDR for observed CV residual being smaller than "
            "type-permuted null (lineage absorbs residual). Non-absorbed fraction "
            "is a secondary axis, not the primary DMR-universe buffer prevalence."
        ),
    }
    (out / "neutrality_fdr_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    md = [
        "# Residual FDR / CV residual shares",
        "",
        f"- Patients: **{len(types)}** | probes: **{len(probes)}** | perms: **{n_perm}**",
        f"- Mean CV residual (all probes): **{100*summary['all_probes']['mean_cv_frac_residual']:.2f}%**",
        f"- Mean CV residual (TN-DMR universe): **{100*summary['tn_dmr_universe'].get('mean_cv_frac_residual', float('nan')):.2f}%**"
        if summary["tn_dmr_universe"]["n"]
        else "- TN-DMR universe: n/a",
        f"- Frac non-absorbed at q<0.1 (all): **{100*summary['all_probes']['frac_non_absorbed_q01']:.2f}%**",
        f"- Frac non-absorbed at q<0.1 (TN-DMR): **{100*summary['tn_dmr_universe'].get('frac_non_absorbed_q01', float('nan')):.2f}%**"
        if summary["tn_dmr_universe"]["n"]
        else "",
        "",
    ]
    (out / "NEUTRALITY_FDR.md").write_text("\n".join(md) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
