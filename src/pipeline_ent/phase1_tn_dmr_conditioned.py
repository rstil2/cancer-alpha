#!/usr/bin/env python3
"""Field-conditioned tumor–normal DMR screen (Science/Nature prevalence estimand).

Residualize combined tumor+normal betas on cancer type (+ optional purity),
then re-run the same Welch/BH consensus rules as phase1_tumor_normal_dmr.py.

Primary prevalence (among raw Welch consensus DMRs):
  π_buffer = 1 - n_remain / n_raw
where remain = raw consensus probes that are still consensus after conditioning.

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
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase1_tumor_normal_dmr import probes_to_genes, welch_t_p  # noqa: E402

TUMOR_PKL = ROOT / "data" / "ent_pancan33" / "methylation_features_wide.pkl"
TUMOR_META = ROOT / "data" / "ent_pancan33" / "methylation_metadata.csv"
RAW_DMR = ROOT / "science" / "epigenetic_buffer" / "phase1" / "tn_dmr"
ANNO = ROOT / "data" / "ent_pancan33" / "external" / "HM450.hg38.manifest.gencode.v36.tsv"
PURITY = ROOT / "data" / "ent_pancan33" / "purity_estimates_normalized.csv"
OUT = ROOT / "science" / "epigenetic_buffer" / "phase1" / "tn_dmr_conditioned"


def one_hot(types: pd.Series) -> tuple[np.ndarray, list[str]]:
    cats = sorted(types.astype(str).unique())
    keep = cats[1:]
    mat = np.zeros((len(types), len(keep)), dtype=np.float64)
    idx = {c: i for i, c in enumerate(keep)}
    for i, t in enumerate(types.astype(str).values):
        j = idx.get(t)
        if j is not None:
            mat[i, j] = 1.0
    return mat, keep


def residualize(
    Y: np.ndarray,
    types: pd.Series,
    purity: np.ndarray | None,
) -> np.ndarray:
    """OLS residualize probes on intercept + type (+ optional purity)."""
    type_mat, _ = one_hot(types)
    blocks = [np.ones((len(types), 1), dtype=np.float64), type_mat]
    if purity is not None:
        p = purity.astype(np.float64).copy()
        p = (p - np.nanmean(p)) / (np.nanstd(p) + 1e-8)
        p = np.nan_to_num(p, nan=0.0)
        blocks.append(p.reshape(-1, 1))
    X = np.concatenate(blocks, axis=1)
    # Column-wise lstsq for memory; Y may be float32
    Y64 = Y.astype(np.float64, copy=False)
    beta, _, _, _ = np.linalg.lstsq(X, Y64, rcond=None)
    return (Y64 - X @ beta).astype(np.float32)


def run_screen(
    tumor: pd.DataFrame,
    tumor_types: pd.Series,
    normals: pd.DataFrame,
    norm_types: pd.Series,
    usable_types: list[str],
    probe_cols: list[str],
    min_tumors: int,
    min_normals: int,
    fdr: float,
    min_abs_delta: float,
    min_types: int,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    call_matrix = pd.DataFrame(False, index=probe_cols, columns=usable_types)
    per_type_rows = []
    for ctype in usable_types:
        t_ids = tumor_types.index[tumor_types.astype(str) == ctype]
        n_ids = norm_types.index[norm_types.astype(str) == ctype]
        if len(t_ids) < min_tumors or len(n_ids) < min_normals:
            continue
        T = tumor.loc[t_ids, probe_cols].to_numpy(dtype=np.float32, copy=False)
        N = normals.loc[n_ids, probe_cols].to_numpy(dtype=np.float32, copy=False)
        delta, _, p = welch_t_p(T, N)
        finite = np.isfinite(p)
        q = np.full_like(p, np.nan)
        if finite.sum() > 0:
            _, q_corr, _, _ = multipletests(p[finite], method="fdr_bh")
            q[finite] = q_corr
        is_dmr = finite & (q < fdr) & (np.abs(delta) >= min_abs_delta)
        call_matrix.loc[:, ctype] = is_dmr
        n_dmr = int(is_dmr.sum())
        per_type_rows.append(
            {
                "cancer_type": ctype,
                "n_tumor": int(len(t_ids)),
                "n_normal": int(len(n_ids)),
                "n_dmr": n_dmr,
                "frac_dmr": float(n_dmr / len(probe_cols)),
            }
        )
        print(f"  {ctype}: T={len(t_ids)} N={len(n_ids)} DMRs={n_dmr}", flush=True)
    per_type = pd.DataFrame(per_type_rows)
    consensus = call_matrix.sum(axis=1).astype(int) >= min_types
    probes = list(call_matrix.index[consensus])
    return call_matrix, per_type, probes


def main():
    ap = argparse.ArgumentParser(description="Field-conditioned TN-DMR prevalence")
    ap.add_argument("--min-normals", type=int, default=10)
    ap.add_argument("--min-tumors", type=int, default=20)
    ap.add_argument("--fdr", type=float, default=0.05)
    ap.add_argument("--min-abs-delta", type=float, default=0.2)
    ap.add_argument("--min-types", type=int, default=2)
    ap.add_argument(
        "--conditioning",
        choices=["type", "type_purity"],
        default="type_purity",
        help="Primary prevalence uses type_purity",
    )
    ap.add_argument("--output-dir", type=Path, default=OUT)
    ap.add_argument("--smoke", action="store_true", help="Subsample probes for speed")
    args = ap.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    print("Loading tumor + cached normals...", flush=True)
    tumor = pickle.load(open(TUMOR_PKL, "rb"))
    meta = pd.read_csv(TUMOR_META)
    meta["patient_id"] = meta["patient_id"].astype(str)
    tumor.index = tumor.index.astype(str)
    meta = meta.drop_duplicates("patient_id").set_index("patient_id")
    shared = tumor.index.intersection(meta.index)
    tumor = tumor.loc[shared]
    meta = meta.loc[shared]
    probe_cols = [c for c in tumor.columns if str(c).startswith("cg")]
    if args.smoke:
        probe_cols = probe_cols[:2000]
        print(f"  SMOKE: {len(probe_cols)} probes", flush=True)
    tumor = tumor[probe_cols]

    normals = pickle.load(open(RAW_DMR / "normal_methylation_features.pkl", "rb"))
    nmeta = pd.read_csv(RAW_DMR / "normal_methylation_metadata.csv")
    normals.index = nmeta["patient_id"].astype(str).values
    normals = normals.reindex(columns=probe_cols)
    norm_types = pd.Series(nmeta["cancer_type"].astype(str).values, index=normals.index)

    raw_probes = [
        p.strip()
        for p in (RAW_DMR / "tn_dmr_probe_ids.txt").read_text().splitlines()
        if p.strip() and (not args.smoke or p.strip() in probe_cols)
    ]
    if args.smoke:
        # smoke: define raw universe as probes that pass unconditioned screen on smoke set
        raw_probes = [p for p in raw_probes if p in probe_cols]

    type_counts_n = norm_types.value_counts()
    type_counts_t = meta["cancer_type"].astype(str).value_counts()
    usable = sorted(
        [
            ct
            for ct in type_counts_n.index
            if type_counts_n[ct] >= args.min_normals and type_counts_t.get(ct, 0) >= args.min_tumors
        ]
    )
    print(f"  usable types={len(usable)} raw_consensus={len(raw_probes)}", flush=True)

    # Build combined matrices for residualization
    t_types = meta["cancer_type"].astype(str)
    purity_series = None
    if args.conditioning == "type_purity":
        pur = pd.read_csv(PURITY)
        pur["patient_id"] = pur["patient_id"].astype(str)
        pur = pur.drop_duplicates("patient_id").set_index("patient_id")["purity"]
        # tumors: ABSOLUTE; normals: 1.0
        t_pur = pur.reindex(tumor.index).astype(float)
        # drop tumors without purity for primary conditioned run
        keep_t = t_pur.notna()
        print(f"  tumors with purity={int(keep_t.sum())}/{len(tumor)}", flush=True)
        tumor = tumor.loc[keep_t]
        t_types = t_types.loc[keep_t]
        t_pur = t_pur.loc[keep_t]
        # Build purity in stack order (tumor then normal); do not concat Series
        # with overlapping patient IDs between matched T/N.
        pur_arr_t = t_pur.to_numpy(dtype=np.float64)
        pur_arr_n = np.ones(len(normals), dtype=np.float64)
        purity_arr_stacked = np.concatenate([pur_arr_t, pur_arr_n])
    else:
        purity_arr_stacked = None

    Y_t = tumor.to_numpy(dtype=np.float32, copy=False)
    Y_n = normals.to_numpy(dtype=np.float32, copy=False)
    Y = np.vstack([Y_t, Y_n])
    types_all = pd.Series(
        np.concatenate([t_types.to_numpy(dtype=str), norm_types.to_numpy(dtype=str)])
    )
    pur_arr = purity_arr_stacked

    print(f"Residualizing on {args.conditioning} (n={Y.shape[0]}, p={Y.shape[1]})...", flush=True)
    Y_res = residualize(Y, types_all, pur_arr)
    n_t = len(tumor)
    tumor_res = pd.DataFrame(Y_res[:n_t], index=tumor.index, columns=probe_cols)
    normals_res = pd.DataFrame(Y_res[n_t:], index=normals.index, columns=probe_cols)

    print("Per-type Welch on residuals...", flush=True)
    call_matrix, per_type, cond_probes = run_screen(
        tumor_res,
        t_types,
        normals_res,
        norm_types,
        usable,
        probe_cols,
        args.min_tumors,
        args.min_normals,
        args.fdr,
        args.min_abs_delta,
        args.min_types,
    )

    raw_set = set(raw_probes)
    cond_set = set(cond_probes)
    remain = sorted(raw_set & cond_set)
    n_raw = len(raw_set)
    n_remain = len(remain)
    n_cond_all = len(cond_set)
    frac_buffer = (1.0 - n_remain / n_raw) if n_raw else float("nan")
    jaccard = (len(raw_set & cond_set) / len(raw_set | cond_set)) if (raw_set or cond_set) else float("nan")

    genes_remain = probes_to_genes(remain, ANNO)
    genes_cond = probes_to_genes(cond_probes, ANNO)

    call_matrix.to_csv(out / "probe_by_type_conditioned_dmr_calls.csv")
    per_type.to_csv(out / "per_type_conditioned_dmr_summary.csv", index=False)
    (out / "conditioned_consensus_probe_ids.txt").write_text(
        "\n".join(cond_probes) + ("\n" if cond_probes else "")
    )
    (out / "conditioned_remaining_raw_probe_ids.txt").write_text(
        "\n".join(remain) + ("\n" if remain else "")
    )
    (out / "conditioned_remaining_gene_symbols.txt").write_text(
        "\n".join(genes_remain) + ("\n" if genes_remain else "")
    )
    (out / "conditioned_consensus_gene_symbols.txt").write_text(
        "\n".join(genes_cond) + ("\n" if genes_cond else "")
    )

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "estimand": "tn_dmr_field_conditioned_prevalence",
        "conditioning": args.conditioning,
        "method": "welch_bh_on_residuals",
        "thresholds": {
            "min_normals": args.min_normals,
            "min_tumors": args.min_tumors,
            "fdr": args.fdr,
            "min_abs_delta": args.min_abs_delta,
            "min_types_for_consensus": args.min_types,
        },
        "n_usable_types": len(usable),
        "n_probes_tested": len(probe_cols),
        "n_raw_consensus_probes": n_raw,
        "n_conditioned_consensus_probes": n_cond_all,
        "n_remain_in_raw_universe": n_remain,
        "frac_buffer_among_raw_dmrs": frac_buffer,
        "frac_remain_among_raw_dmrs": (n_remain / n_raw) if n_raw else None,
        "probe_jaccard_raw_vs_conditioned_consensus": jaccard,
        "n_remaining_genes": len(genes_remain),
        "n_conditioned_consensus_genes": len(genes_cond),
        "smoke": bool(args.smoke),
        "note": (
            "Within-type, type indicators are constant; type+purity residualization "
            "primarily removes purity-driven TN shifts. Prevalence is among raw "
            "Welch consensus DMRs (NEUTRALITY_ESTIMAND.md)."
        ),
    }
    (out / "tn_dmr_conditioned_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    md = [
        "# Field-conditioned TN-DMR (prevalence estimand)",
        "",
        f"- Conditioning: **{args.conditioning}**",
        f"- Raw Welch consensus: **{n_raw}**",
        f"- Conditioned consensus (all probes): **{n_cond_all}**",
        f"- Remain in raw universe: **{n_remain}**",
        f"- **Buffer among raw DMRs: {100*frac_buffer:.2f}%**"
        if n_raw
        else "- Buffer: n/a",
        f"- Remaining genes: **{len(genes_remain)}**",
        "",
        "## Per-type (conditioned)",
        "",
        per_type.to_string(index=False) if len(per_type) else "(none)",
        "",
    ]
    (out / "TN_DMR_CONDITIONED.md").write_text("\n".join(md) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
