"""Vectorized Epigenetic Neutrality Test (E-NT) null models.

Models locus methylation Y (n × k) against design X (n × p):

  Y ≈ L(cancer type) + M(somatic) + E

Variance fractions per probe (full-sample, exploratory for Fig 1B):
  lineage  ≈ R²(type-only)
  somatic  ≈ R²(type+somatic) − R²(type-only)
  residual ≈ 1 − R²(type+somatic)

Lineage significance: partition-confined type-label permutations of R²_L.
Candidate sets (Phase 1 engineering — not DepMap-validated drivers):
  high_residual = residual fraction ≥ residual_quantile threshold
  lineage_dominated = lineage fraction ≥ lineage_quantile threshold
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


def one_hot_types(types: pd.Series) -> tuple[np.ndarray, list[str]]:
    cats = sorted(types.astype(str).unique())
    keep = cats[1:]
    mat = np.zeros((len(types), len(keep)), dtype=np.float64)
    idx = {c: i for i, c in enumerate(keep)}
    for i, t in enumerate(types.astype(str).values):
        j = idx.get(t)
        if j is not None:
            mat[i, j] = 1.0
    return mat, [f"type_{c}" for c in keep]


def build_design(
    types: pd.Series,
    somatic: pd.DataFrame | None = None,
) -> tuple[np.ndarray, list[str]]:
    type_mat, type_names = one_hot_types(types)
    blocks = [np.ones((len(types), 1), dtype=np.float64), type_mat]
    names = ["intercept", *type_names]
    if somatic is not None and somatic.shape[1] > 0:
        s = somatic.astype(np.float64).copy()
        mu = s.mean(axis=0)
        sd = s.std(axis=0).replace(0.0, 1.0)
        s = (s - mu) / sd
        blocks.append(s.values)
        names.extend(list(s.columns.astype(str)))
    X = np.concatenate(blocks, axis=1)
    return X, names


def _fit_multiresponse(X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    beta, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
    resid = Y - X @ beta
    return beta, resid


def r2_from_resid(Y: np.ndarray, resid: np.ndarray) -> np.ndarray:
    ss_tot = np.sum((Y - Y.mean(axis=0)) ** 2, axis=0)
    ss_res = np.sum(resid**2, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = 1.0 - ss_res / np.maximum(ss_tot, 1e-12)
    return np.clip(r2, 0.0, 1.0)


def variance_decomposition(
    Y: np.ndarray,
    types: pd.Series,
    somatic: pd.DataFrame | None,
    purity: pd.Series | None = None,
) -> dict[str, np.ndarray]:
    """Decompose R² into lineage / somatic / optional purity / residual."""
    X_l, _ = build_design(types, somatic=None)
    _, resid_l = _fit_multiresponse(X_l, Y)
    r2_l = r2_from_resid(Y, resid_l)

    som_only = None
    if somatic is not None and somatic.shape[1] > 0:
        som_only = somatic.copy()
    X_lm, _ = build_design(types, somatic=som_only)
    _, resid_lm = _fit_multiresponse(X_lm, Y)
    r2_lm = r2_from_resid(Y, resid_lm)

    r2_full = r2_lm
    frac_purity = np.zeros_like(r2_l)
    if purity is not None:
        pur_df = pd.DataFrame({"purity": purity.astype(np.float64).values}, index=types.index)
        if som_only is not None:
            som_p = pd.concat([som_only, pur_df], axis=1)
        else:
            som_p = pur_df
        X_lmp, _ = build_design(types, somatic=som_p)
        _, resid_lmp = _fit_multiresponse(X_lmp, Y)
        r2_full = r2_from_resid(Y, resid_lmp)
        frac_purity = np.clip(r2_full - r2_lm, 0.0, 1.0)

    return {
        "r2_lineage": r2_l,
        "r2_lineage_somatic": r2_lm,
        "r2_full": r2_full,
        "frac_lineage": r2_l,
        "frac_somatic": np.clip(r2_lm - r2_l, 0.0, 1.0),
        "frac_purity": frac_purity,
        "frac_residual": np.clip(1.0 - r2_full, 0.0, 1.0),
    }


def _align_type_design(types_tr: pd.Series, types_te: pd.Series):
    type_mat_tr, names = one_hot_types(types_tr)
    keep = [n.replace("type_", "") for n in names]
    type_mat_te = np.zeros((len(types_te), len(keep)), dtype=np.float64)
    idx = {c: i for i, c in enumerate(keep)}
    for i, t in enumerate(types_te.astype(str).values):
        j = idx.get(t)
        if j is not None:
            type_mat_te[i, j] = 1.0
    X_tr = np.concatenate([np.ones((type_mat_tr.shape[0], 1)), type_mat_tr], axis=1)
    X_te = np.concatenate([np.ones((type_mat_te.shape[0], 1)), type_mat_te], axis=1)
    return X_tr, X_te


def run_lineage_r2_permutations(
    Y: np.ndarray,
    types: pd.Series,
    n_folds: int = 5,
    n_permutations: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """Partition-confined test: observed test R²_L vs type-label permutations on train."""
    rng = np.random.RandomState(seed)
    y_enc = types.astype(str).values
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    n_probes = Y.shape[1]
    obs = np.zeros((n_folds, n_probes), dtype=np.float64)
    null = np.zeros((n_folds, n_permutations, n_probes), dtype=np.float64)
    idx_all = np.arange(Y.shape[0])

    for fold_i, (tr, te) in enumerate(skf.split(idx_all, y_enc)):
        types_tr = types.iloc[tr]
        types_te = types.iloc[te]
        Y_tr = Y[tr].astype(np.float64)
        Y_te = Y[te].astype(np.float64)

        X_tr, X_te = _align_type_design(types_tr, types_te)
        beta, _ = _fit_multiresponse(X_tr, Y_tr)
        resid_te = Y_te - X_te @ beta
        obs[fold_i] = r2_from_resid(Y_te, resid_te)

        for p in range(n_permutations):
            shuffled = types_tr.copy()
            shuffled[:] = rng.permutation(shuffled.values)
            X_tr_p, X_te_p = _align_type_design(shuffled, types_te)
            beta_p, _ = _fit_multiresponse(X_tr_p, Y_tr)
            resid_p = Y_te - X_te_p @ beta_p
            null[fold_i, p] = r2_from_resid(Y_te, resid_p)

        print(f"  Fold {fold_i+1}/{n_folds} done", flush=True)

    obs_mean = obs.mean(axis=0)
    null_flat = null.reshape(-1, n_probes)
    # lineage signal: observed R² larger than null
    p_emp = (np.sum(null_flat >= obs_mean[None, :], axis=0) + 1.0) / (null_flat.shape[0] + 1.0)
    q = _bh_fdr(p_emp)
    return {
        "obs_r2_lineage_test": obs_mean,
        "p_lineage": p_emp,
        "q_lineage": q,
        "n_lineage_sig_q01": int((q < 0.1).sum()),
        "frac_lineage_sig_q01": float((q < 0.1).mean()),
    }


def candidate_sets(
    frac_lineage: np.ndarray,
    frac_residual: np.ndarray,
    q_lineage: np.ndarray | None,
    residual_high_q: float = 0.9,
    lineage_dom_q: float = 0.7,
) -> dict[str, Any]:
    high_resid_cut = float(np.quantile(frac_residual, residual_high_q))
    lin_dom_cut = float(np.quantile(frac_lineage, lineage_dom_q))
    high_residual = frac_residual >= high_resid_cut
    lineage_dominated = frac_lineage >= lin_dom_cut
    lineage_sig = q_lineage < 0.1 if q_lineage is not None else np.ones_like(frac_lineage, dtype=bool)
    # High-residual among lineage-significant probes: leftover after real lineage signal
    residual_candidates = high_residual & lineage_sig
    return {
        "high_residual_cutoff": high_resid_cut,
        "lineage_dominated_cutoff": lin_dom_cut,
        "n_high_residual": int(high_residual.sum()),
        "frac_high_residual": float(high_residual.mean()),
        "n_lineage_dominated": int(lineage_dominated.sum()),
        "frac_lineage_dominated": float(lineage_dominated.mean()),
        "n_residual_candidates": int(residual_candidates.sum()),
        "frac_residual_candidates": float(residual_candidates.mean()),
        "high_residual_mask": high_residual,
        "lineage_dominated_mask": lineage_dominated,
        "residual_candidate_mask": residual_candidates,
    }


def _bh_fdr(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / (np.arange(1, n + 1))
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    out = np.empty_like(q)
    out[order] = q
    return out
