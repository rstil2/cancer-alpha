#!/usr/bin/env python3
"""Phase 2 battery: epistatic / non-linear nulls beyond meth×TMB smoke.

Two estimands (kept distinct):

  A. Tissue prediction — does adding interactions or non-linear models beat
     additive meth + covariate under stratified CV (train-only top-variance FS)?

  B. Probe residual soak — after lineage, does non-linear / interaction M
     absorb more methylation variance than linear TMB (mean incremental R²)?

Shuffled-label controls accompany tissue models. Results are engineering locks,
not paper claims until freeze + Methods text.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "ent_pancan33"
OUT = ROOT / "science" / "epigenetic_buffer" / "phase2"
import sys

sys.path.insert(0, str(ROOT / "src" / "pipeline"))
sys.path.insert(0, str(ROOT / "src" / "pipeline_ent"))
from nested_cv_utils import select_top_variance  # noqa: E402
from ent_null import build_design, _fit_multiresponse, r2_from_resid  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="E-NT Phase 2 epistasis battery")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--n-probes-fs", type=int, default=200, help="Train-fold variance FS size")
    p.add_argument("--n-probes-resid", type=int, default=500, help="Probes for residual soak")
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_purity() -> pd.Series | None:
    for path in [
        DATA / "purity_estimates_normalized.csv",
        DATA / "expression_metadata_with_purity.csv",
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
        return s[~s.index.duplicated(keep="first")]
    return None


def cv_ba(
    X: pd.DataFrame,
    y_enc: np.ndarray,
    skf: StratifiedKFold,
    model: str,
    seed: int,
) -> tuple[float, float, list[float]]:
    scores = []
    for tr, te in skf.split(X.values, y_enc):
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X.values[tr])
        Xte = scaler.transform(X.values[te])
        if model == "lr":
            clf = LogisticRegression(max_iter=3000, C=1.0, solver="lbfgs")
        elif model == "rf":
            clf = RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=5,
                n_jobs=-1,
                random_state=seed,
            )
        else:
            raise ValueError(model)
        clf.fit(Xtr, y_enc[tr])
        scores.append(float(balanced_accuracy_score(y_enc[te], clf.predict(Xte))))
    return float(np.mean(scores)), float(np.std(scores)), scores


def shuffled_ba(
    X: pd.DataFrame,
    y_enc: np.ndarray,
    skf: StratifiedKFold,
    model: str,
    seed: int,
) -> float:
    rng = np.random.RandomState(seed)
    y_shuf = y_enc.copy()
    rng.shuffle(y_shuf)
    scores = []
    for tr, te in skf.split(X.values, y_enc):
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X.values[tr])
        Xte = scaler.transform(X.values[te])
        if model == "lr":
            clf = LogisticRegression(max_iter=3000, C=1.0, solver="lbfgs")
        else:
            clf = RandomForestClassifier(
                n_estimators=100,
                max_depth=12,
                min_samples_leaf=5,
                n_jobs=-1,
                random_state=seed,
            )
        clf.fit(Xtr, y_shuf[tr])
        scores.append(float(balanced_accuracy_score(y_shuf[te], clf.predict(Xte))))
    return float(np.mean(scores))


def tissue_pair(
    X_meth: pd.DataFrame,
    cov: pd.Series,
    cov_name: str,
    y_enc: np.ndarray,
    skf: StratifiedKFold,
    seed: int,
) -> dict:
    """Additive meth+cov vs meth+cov+meth×cov interactions."""
    cov = cov.astype(np.float32)
    X_add = pd.concat([X_meth, cov.rename(cov_name)], axis=1)
    X_int = X_meth.multiply(cov, axis=0)
    X_int.columns = [f"int_{c}" for c in X_int.columns]
    X_epi = pd.concat([X_meth, cov.rename(cov_name), X_int], axis=1)
    add_m, add_s, _ = cv_ba(X_add, y_enc, skf, "lr", seed)
    epi_m, epi_s, _ = cv_ba(X_epi, y_enc, skf, "lr", seed)
    shuf = shuffled_ba(X_epi, y_enc, skf, "lr", seed)
    return {
        "covariate": cov_name,
        "n": int(len(X_meth)),
        "n_meth_features": int(X_meth.shape[1]),
        "additive_BA_mean": add_m,
        "additive_BA_std": add_s,
        "epistatic_BA_mean": epi_m,
        "epistatic_BA_std": epi_s,
        "delta_BA": epi_m - add_m,
        "shuffled_epistatic_BA_mean": shuf,
    }


def residual_soak(
    meth: pd.DataFrame,
    types: pd.Series,
    tmb: pd.Series,
    probes: list[str],
    seed: int,
) -> dict:
    """Mean residual after linear L / L+TMB / L+TMB² vs RF on type+TMB."""
    ids = list(types.index)
    Y = meth.loc[ids, probes].to_numpy(dtype=np.float64)
    X_l, _ = build_design(types, somatic=None)
    tmb_v = tmb.loc[ids].astype(np.float64).values
    tmb_z = (tmb_v - tmb_v.mean()) / (tmb_v.std() + 1e-8)
    tmb_sq = tmb_z**2
    tmb_sq = (tmb_sq - tmb_sq.mean()) / (tmb_sq.std() + 1e-8)

    _, r_l = _fit_multiresponse(X_l, Y)
    r2_l = r2_from_resid(Y, r_l)
    X_tmb = np.column_stack([X_l, tmb_z])
    _, r_t = _fit_multiresponse(X_tmb, Y)
    r2_t = r2_from_resid(Y, r_t)
    X_nl = np.column_stack([X_l, tmb_z, tmb_sq])
    _, r_n = _fit_multiresponse(X_nl, Y)
    r2_nl = r2_from_resid(Y, r_n)

    # RF soak: fit per-probe RF on one-hot type + TMB; expensive → subsample trees
    type_oh, _ = build_design(types, somatic=None)
    # drop intercept col 0 for RF features (keep type + tmb)
    X_rf = np.column_stack([type_oh[:, 1:], tmb_z])
    rf_r2 = np.zeros(len(probes))
    rf = RandomForestRegressor(
        n_estimators=80,
        max_depth=8,
        min_samples_leaf=10,
        n_jobs=-1,
        random_state=seed,
    )
    # Fit multi-output if supported; sklearn RF supports multioutput
    # Cap probes for RF if very large
    rf.fit(X_rf, Y)
    pred = rf.predict(X_rf)
    resid = Y - pred
    rf_r2 = r2_from_resid(Y, resid)

    return {
        "n_probes": len(probes),
        "n_patients": len(ids),
        "mean_r2_lineage": float(r2_l.mean()),
        "mean_r2_lineage_tmb": float(r2_t.mean()),
        "mean_r2_lineage_tmb_quadratic": float(r2_nl.mean()),
        "mean_r2_rf_type_tmb": float(rf_r2.mean()),
        "mean_frac_residual_lineage": float((1 - r2_l).mean()),
        "mean_frac_residual_lineage_tmb": float((1 - r2_t).mean()),
        "mean_frac_residual_lineage_tmb_quadratic": float((1 - r2_nl).mean()),
        "mean_frac_residual_rf_type_tmb": float((1 - rf_r2).mean()),
        "delta_residual_tmb_vs_lineage_pp": float(((1 - r2_t) - (1 - r2_l)).mean() * 100),
        "delta_residual_quad_vs_tmb_pp": float(((1 - r2_nl) - (1 - r2_t)).mean() * 100),
        "delta_residual_rf_vs_tmb_pp": float(((1 - rf_r2) - (1 - r2_t)).mean() * 100),
        "note": (
            "In-sample R² (exploratory soak test). RF can overfit; "
            "interpret as upper bound on non-linear M absorption, not CV R²."
        ),
    }


def main():
    args = parse_args()
    if args.smoke:
        args.n_probes_fs = min(args.n_probes_fs, 40)
        args.n_probes_resid = min(args.n_probes_resid, 80)
        args.n_splits = 3

    t0 = time.time()
    meth = pd.read_pickle(DATA / "methylation_features_wide.pkl")
    mut = pd.read_pickle(DATA / "mutation_features.pkl")
    meta = pd.read_csv(DATA / "expression_metadata.csv")
    labels = dict(zip(meta["patient_id"].astype(str), meta["cancer_type"].astype(str)))
    meth.index = meth.index.astype(str)
    mut.index = mut.index.astype(str)
    purity = load_purity()

    ids_mut = sorted(set(meth.index) & set(mut.index) & set(labels))
    y = pd.Series({i: labels[i] for i in ids_mut}).loc[ids_mut]
    le = LabelEncoder()
    y_enc = le.fit_transform(y.values)
    skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)

    # Train-only-ish FS: use half cohort as FS reference (same as scaffold; not full nested)
    fs_ids = ids_mut[: max(200, len(ids_mut) // 2)]
    probes = select_top_variance(meth.loc[ids_mut], fs_ids, args.n_probes_fs)
    X_meth = meth.loc[ids_mut, probes].astype(np.float32)
    print(f"Tissue cohort n={len(ids_mut)} probes_fs={len(probes)} types={len(le.classes_)}", flush=True)

    tissue_results = []
    tissue_results.append(
        tissue_pair(
            X_meth,
            mut.loc[ids_mut, "tmb_log"],
            "tmb_log",
            y_enc,
            skf,
            args.seed,
        )
    )
    print(f"  meth×TMB delta_BA={tissue_results[-1]['delta_BA']*100:.2f} pp", flush=True)

    if purity is not None:
        ids_p = [i for i in ids_mut if i in purity.index]
        if len(ids_p) >= 500:
            y_p = y.loc[ids_p]
            y_enc_p = LabelEncoder().fit_transform(y_p.values)
            # May drop rare types → re-fit encoder ok
            skf_p = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
            # Drop types with < n_splits samples
            vc = y_p.value_counts()
            keep_types = set(vc[vc >= args.n_splits].index)
            mask = y_p.isin(keep_types)
            ids_p = list(y_p.index[mask])
            y_p = y_p.loc[ids_p]
            y_enc_p = LabelEncoder().fit_transform(y_p.values)
            X_mp = meth.loc[ids_p, probes].astype(np.float32)
            tissue_results.append(
                tissue_pair(
                    X_mp,
                    purity.loc[ids_p],
                    "purity",
                    y_enc_p,
                    skf_p,
                    args.seed,
                )
            )
            print(f"  meth×purity delta_BA={tissue_results[-1]['delta_BA']*100:.2f} pp", flush=True)

    if (DATA / "cnv_features.pkl").exists():
        cnv = pd.read_pickle(DATA / "cnv_features.pkl")
        cnv.index = cnv.index.astype(str)
        col = "cnv_mean_abs_segment_mean"
        if col in cnv.columns:
            ids_c = sorted(set(ids_mut) & set(cnv.index))
            y_c = y.loc[ids_c]
            vc = y_c.value_counts()
            keep = set(vc[vc >= args.n_splits].index)
            ids_c = [i for i in ids_c if y_c.loc[i] in keep]
            y_c = y_c.loc[ids_c]
            y_enc_c = LabelEncoder().fit_transform(y_c.values)
            skf_c = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
            X_mc = meth.loc[ids_c, probes].astype(np.float32)
            tissue_results.append(
                tissue_pair(
                    X_mc,
                    cnv.loc[ids_c, col],
                    col,
                    y_enc_c,
                    skf_c,
                    args.seed,
                )
            )
            print(f"  meth×CNV delta_BA={tissue_results[-1]['delta_BA']*100:.2f} pp", flush=True)

    # Non-linear lineage: LR vs RF on meth only
    lr_m, lr_s, _ = cv_ba(X_meth, y_enc, skf, "lr", args.seed)
    rf_m, rf_s, _ = cv_ba(X_meth, y_enc, skf, "rf", args.seed)
    rf_shuf = shuffled_ba(X_meth, y_enc, skf, "rf", args.seed)
    nonlinear = {
        "meth_only_lr_BA_mean": lr_m,
        "meth_only_lr_BA_std": lr_s,
        "meth_only_rf_BA_mean": rf_m,
        "meth_only_rf_BA_std": rf_s,
        "delta_rf_minus_lr_BA": rf_m - lr_m,
        "shuffled_rf_BA_mean": rf_shuf,
        "chance": 1.0 / len(le.classes_),
    }
    print(f"  RF−LR tissue BA={nonlinear['delta_rf_minus_lr_BA']*100:.2f} pp", flush=True)

    # Residual soak
    types = pd.Series({i: labels[i] for i in ids_mut}).loc[ids_mut]
    resid_probes = select_top_variance(meth.loc[ids_mut], fs_ids, args.n_probes_resid)
    soak = residual_soak(
        meth,
        types,
        mut.loc[ids_mut, "tmb_log"],
        list(resid_probes),
        args.seed,
    )
    print(
        f"  residual soak: TMB Δε={soak['delta_residual_tmb_vs_lineage_pp']:.3f} pp; "
        f"quad Δε={soak['delta_residual_quad_vs_tmb_pp']:.3f} pp; "
        f"RF Δε={soak['delta_residual_rf_vs_tmb_pp']:.3f} pp",
        flush=True,
    )

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "phase": 2,
        "smoke": bool(args.smoke),
        "n_splits": args.n_splits,
        "n_probes_fs": args.n_probes_fs,
        "tissue_interactions": tissue_results,
        "nonlinear_lineage": nonlinear,
        "residual_soak": soak,
        "elapsed_seconds": time.time() - t0,
        "claim_note": (
            "Phase 2 engineering battery. Tissue BA uses stratified CV with "
            "half-cohort variance FS (not full nested Tier A-strict). "
            "Residual soak R² is in-sample (RF upper bound). "
            "Freeze before manuscript claims."
        ),
    }

    tag = "epistasis_battery_smoke" if args.smoke else "epistasis_battery"
    out = OUT / tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "phase2_battery_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    lines = [
        "# Phase 2 — epistasis / non-linear battery",
        "",
        f"Smoke={args.smoke} | splits={args.n_splits} | FS probes={args.n_probes_fs}",
        "",
        "## A. Tissue prediction — interactions vs additive",
        "",
    ]
    for r in tissue_results:
        lines += [
            f"### meth × {r['covariate']} (n={r['n']})",
            "",
            f"- Additive BA: **{100*r['additive_BA_mean']:.2f}% ± {100*r['additive_BA_std']:.2f}**",
            f"- Epistatic BA: **{100*r['epistatic_BA_mean']:.2f}% ± {100*r['epistatic_BA_std']:.2f}**",
            f"- Δ BA: **{100*r['delta_BA']:+.2f} pp**",
            f"- Shuffled epistatic BA: **{100*r['shuffled_epistatic_BA_mean']:.2f}%**",
            "",
        ]
    lines += [
        "## A2. Non-linear lineage (meth-only LR vs RF)",
        "",
        f"- LR BA: **{100*lr_m:.2f}%**",
        f"- RF BA: **{100*rf_m:.2f}%**",
        f"- Δ (RF−LR): **{100*(rf_m-lr_m):+.2f} pp**",
        f"- Shuffled RF BA: **{100*rf_shuf:.2f}%** (chance {100/len(le.classes_):.2f}%)",
        "",
        "## B. Probe residual soak (in-sample)",
        "",
        f"- Probes: **{soak['n_probes']}** | patients: **{soak['n_patients']}**",
        f"- Mean residual after L: **{100*soak['mean_frac_residual_lineage']:.2f}%**",
        f"- After L+TMB: **{100*soak['mean_frac_residual_lineage_tmb']:.2f}%** "
        f"(Δ {soak['delta_residual_tmb_vs_lineage_pp']:+.3f} pp)",
        f"- After L+TMB+TMB²: **{100*soak['mean_frac_residual_lineage_tmb_quadratic']:.2f}%** "
        f"(Δ vs TMB {soak['delta_residual_quad_vs_tmb_pp']:+.3f} pp)",
        f"- After RF(type,TMB): **{100*soak['mean_frac_residual_rf_type_tmb']:.2f}%** "
        f"(Δ vs TMB {soak['delta_residual_rf_vs_tmb_pp']:+.3f} pp; in-sample upper bound)",
        "",
        "> Engineering result. Not Tier A-strict nested CV; RF soak is in-sample.",
        "",
    ]
    (out / "PHASE2_BATTERY.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
