#!/usr/bin/env python3
"""Tumor vs Solid Tissue Normal methylation DMR screen for E-NT Phase 3.

Uses the locked PanCan33 tumor probe universe (methylation_features_wide.pkl)
and local Solid Tissue Normal SeSAMe beta files from file_patient_mapping.csv.

Per cancer type with >= min_normals:
  Welch t-test (tumor vs normal) on each probe; BH-FDR within type;
  call DMR if q < fdr and |Δ mean β| >= min_abs_delta.

Consensus DMR probes: significant in >= min_types cancer types.
Maps probes → genes via Zhou HM450 GENCODE annotation for DepMap contrast.

This is a Python Welch/BH screen (not R limma/DSS). Document as such.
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
sys.path.insert(0, str(ROOT / "src" / "pipeline"))
from step2b_methylation_features import parse_methylation_betas_filtered  # noqa: E402

MAPPING = ROOT / "data" / "file_patient_mapping.csv"
TUMOR_PKL = ROOT / "data" / "ent_pancan33" / "methylation_features_wide.pkl"
TUMOR_META = ROOT / "data" / "ent_pancan33" / "methylation_metadata.csv"
ANNO = ROOT / "data" / "ent_pancan33" / "external" / "HM450.hg38.manifest.gencode.v36.tsv"
OUT = ROOT / "science" / "epigenetic_buffer" / "phase1" / "tn_dmr"


def welch_t_p(t: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Welch t-test across columns. Returns delta, t-stat, two-sided p."""
    from scipy import stats

    mt = np.nanmean(t, axis=0)
    mn = np.nanmean(n, axis=0)
    vt = np.nanvar(t, axis=0, ddof=1)
    vn = np.nanvar(n, axis=0, ddof=1)
    nt = np.sum(~np.isnan(t), axis=0).astype(float)
    nn = np.sum(~np.isnan(n), axis=0).astype(float)
    delta = mt - mn
    se2 = vt / nt + vn / nn
    with np.errstate(divide="ignore", invalid="ignore"):
        tstat = delta / np.sqrt(se2)
        # Welch–Satterthwaite df
        num = se2**2
        den = (vt / nt) ** 2 / (nt - 1) + (vn / nn) ** 2 / (nn - 1)
        df = num / den
    valid = np.isfinite(tstat) & np.isfinite(df) & (nt >= 2) & (nn >= 2) & (se2 > 0)
    p = np.full(t.shape[1], np.nan, dtype=float)
    p[valid] = 2 * stats.t.sf(np.abs(tstat[valid]), df[valid])
    tstat = np.where(valid, tstat, np.nan)
    return delta, tstat, p


def probes_to_genes(probes: list[str], anno_path: Path) -> list[str]:
    anno = pd.read_csv(anno_path, sep="\t")
    id_col = "probeID" if "probeID" in anno.columns else anno.columns[0]
    gene_col = "genesUniq" if "genesUniq" in anno.columns else "geneNames"
    sub = anno[anno[id_col].isin(probes)][[id_col, gene_col]]
    genes: list[str] = []
    for g in sub[gene_col].dropna().astype(str):
        for part in g.replace(",", ";").split(";"):
            part = part.strip()
            if part:
                genes.append(part)
    return sorted(set(genes))


def main():
    ap = argparse.ArgumentParser(description="Tumor–normal methylation DMR screen")
    ap.add_argument("--min-normals", type=int, default=10)
    ap.add_argument("--min-tumors", type=int, default=20)
    ap.add_argument("--fdr", type=float, default=0.05)
    ap.add_argument("--min-abs-delta", type=float, default=0.2)
    ap.add_argument("--min-types", type=int, default=2, help="Consensus: ≥N types call DMR")
    ap.add_argument("--force-reparse", action="store_true", help="Re-parse normal beta files")
    ap.add_argument("--output-dir", type=Path, default=OUT)
    args = ap.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    print("Loading tumor methylation matrix...", flush=True)
    tumor = pickle.load(open(TUMOR_PKL, "rb"))
    if not isinstance(tumor, pd.DataFrame):
        raise TypeError(f"Expected DataFrame, got {type(tumor)}")
    meta = pd.read_csv(TUMOR_META)
    probe_cols = [c for c in tumor.columns if str(c).startswith("cg")]
    tumor = tumor[probe_cols]
    # Align tumor rows to metadata by patient_id (index may already be patient_id)
    if tumor.index.name is None or "TCGA-" in str(tumor.index[0]):
        tumor = tumor.copy()
        tumor.index = tumor.index.astype(str)
    meta = meta.copy()
    meta["patient_id"] = meta["patient_id"].astype(str)
    meta = meta.drop_duplicates("patient_id", keep="first").set_index("patient_id")
    shared = tumor.index.intersection(meta.index)
    tumor = tumor.loc[shared]
    meta = meta.loc[shared]
    print(f"  tumors={len(tumor)} probes={len(probe_cols)}", flush=True)

    mp = pd.read_csv(MAPPING, low_memory=False)
    normals_map = mp[
        (mp["data_type"] == "methylation")
        & (mp["sample_type"] == "Solid Tissue Normal")
        & (mp["has_local_file"] == True)
    ].drop_duplicates(subset=["case_submitter_id", "project_id"], keep="first")
    print(f"  normal files={len(normals_map)}", flush=True)

    type_counts = (
        pd.DataFrame(
            {
                "tumor": meta["cancer_type"].value_counts(),
                "normal": normals_map["project_id"].value_counts(),
            }
        )
        .dropna()
        .astype(int)
    )
    usable = type_counts[
        (type_counts["normal"] >= args.min_normals)
        & (type_counts["tumor"] >= args.min_tumors)
    ].sort_values("normal", ascending=False)
    usable.to_csv(out / "type_counts_usable.csv")
    print(f"  usable types (≥{args.min_normals} normals): {len(usable)}", flush=True)
    print(usable.to_string())

    allowed = set(probe_cols)
    probe_to_idx = {p: i for i, p in enumerate(probe_cols)}
    normals_pkl = out / "normal_methylation_features.pkl"
    normals_meta_csv = out / "normal_methylation_metadata.csv"
    if normals_pkl.exists() and normals_meta_csv.exists() and not args.force_reparse:
        print(f"\nReusing cached normals: {normals_pkl}", flush=True)
        normals_df = pickle.load(open(normals_pkl, "rb"))
        normals_df = normals_df.reindex(columns=probe_cols)
        norm_mat = normals_df.to_numpy(dtype=np.float32, copy=False)
        norm_meta = pd.read_csv(normals_meta_csv)
        kept = len(norm_meta)
        print(f"  normals kept={kept}", flush=True)
    else:
        n_norm = len(normals_map)
        norm_mat = np.full((n_norm, len(probe_cols)), np.nan, dtype=np.float32)
        norm_pids: list[str] = []
        norm_types: list[str] = []
        kept = 0
        print(f"\nParsing {n_norm} normal beta files (probe-filtered)...", flush=True)
        for i, (_, row) in enumerate(normals_map.iterrows()):
            probes = parse_methylation_betas_filtered(row["local_path"], allowed_probes=allowed)
            if not probes:
                continue
            for pid, val in probes.items():
                j = probe_to_idx.get(pid)
                if j is not None:
                    norm_mat[kept, j] = val
            norm_pids.append(row["case_submitter_id"])
            norm_types.append(row["project_id"])
            kept += 1
            if (i + 1) % 50 == 0:
                print(f"  parsed {i+1}/{n_norm} (kept {kept})", flush=True)
        norm_mat = norm_mat[:kept]
        norm_meta = pd.DataFrame({"patient_id": norm_pids, "cancer_type": norm_types})
        print(f"  normals kept={kept}", flush=True)
        normals_df = pd.DataFrame(norm_mat, index=norm_pids, columns=probe_cols)
        normals_df.to_pickle(normals_pkl)
        norm_meta.to_csv(normals_meta_csv, index=False)

    per_type_rows = []
    call_matrix = pd.DataFrame(False, index=probe_cols, columns=list(usable.index))
    delta_matrix = pd.DataFrame(np.nan, index=probe_cols, columns=list(usable.index))

    print("\nPer-type Welch DMR tests...", flush=True)
    for ctype in usable.index:
        t_mask = (meta["cancer_type"] == ctype).to_numpy()
        n_mask = (norm_meta["cancer_type"] == ctype).to_numpy()
        T = tumor.to_numpy(dtype=np.float32, copy=False)[t_mask]
        N = norm_mat[n_mask]
        if T.shape[0] < args.min_tumors or N.shape[0] < args.min_normals:
            continue
        delta, tstat, p = welch_t_p(T, N)
        finite = np.isfinite(p)
        q = np.full_like(p, np.nan)
        if finite.sum() > 0:
            _, q_corr, _, _ = multipletests(p[finite], method="fdr_bh")
            q[finite] = q_corr
        is_dmr = finite & (q < args.fdr) & (np.abs(delta) >= args.min_abs_delta)
        call_matrix.loc[:, ctype] = is_dmr
        delta_matrix.loc[:, ctype] = delta
        n_dmr = int(is_dmr.sum())
        per_type_rows.append(
            {
                "cancer_type": ctype,
                "n_tumor": int(T.shape[0]),
                "n_normal": int(N.shape[0]),
                "n_dmr": n_dmr,
                "frac_dmr": float(n_dmr / len(probe_cols)),
                "mean_abs_delta_dmr": float(np.abs(delta[is_dmr]).mean()) if n_dmr else None,
            }
        )
        print(
            f"  {ctype}: T={T.shape[0]} N={N.shape[0]} DMRs={n_dmr} "
            f"({100*n_dmr/len(probe_cols):.1f}%)",
            flush=True,
        )

    per_type = pd.DataFrame(per_type_rows)
    per_type.to_csv(out / "per_type_dmr_summary.csv", index=False)

    n_types_hit = call_matrix.sum(axis=1).astype(int)
    consensus = n_types_hit >= args.min_types
    dmr_probes = list(call_matrix.index[consensus])
    mean_abs_delta = delta_matrix.abs().mean(axis=1)

    probe_table = pd.DataFrame(
        {
            "probe": call_matrix.index,
            "n_types_dmr": n_types_hit.values,
            "is_consensus_dmr": consensus.values,
            "mean_abs_delta_across_types": mean_abs_delta.values,
        }
    )
    probe_table.to_csv(out / "probe_tn_dmr_calls.csv", index=False)
    call_matrix.to_csv(out / "probe_by_type_dmr_calls.csv")

    genes = probes_to_genes(dmr_probes, ANNO)
    (out / "tn_dmr_gene_symbols.txt").write_text("\n".join(genes) + ("\n" if genes else ""))
    (out / "tn_dmr_probe_ids.txt").write_text("\n".join(dmr_probes) + ("\n" if dmr_probes else ""))

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "method": "welch_t_bh_fdr_python",
        "not_limma": True,
        "note": (
            "Python Welch t-test + BH-FDR per cancer type; not R limma/DSS. "
            "Solid Tissue Normal only; blood normals excluded."
        ),
        "thresholds": {
            "min_normals": args.min_normals,
            "min_tumors": args.min_tumors,
            "fdr": args.fdr,
            "min_abs_delta": args.min_abs_delta,
            "min_types_for_consensus": args.min_types,
        },
        "n_probes_tested": len(probe_cols),
        "n_usable_types": int(len(usable)),
        "n_normals_parsed": int(kept),
        "n_consensus_dmr_probes": int(len(dmr_probes)),
        "n_dmr_genes": int(len(genes)),
        "per_type": per_type.to_dict(orient="records"),
        "outputs": {
            "probe_calls": str((out / "probe_tn_dmr_calls.csv").relative_to(ROOT)),
            "genes": str((out / "tn_dmr_gene_symbols.txt").relative_to(ROOT)),
        },
    }
    (out / "tn_dmr_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    md = [
        "# Tumor–normal methylation DMR screen",
        "",
        f"- Method: **Welch t-test + BH-FDR** (Python; not limma)",
        f"- Types with ≥{args.min_normals} Solid Tissue Normals: **{len(usable)}**",
        f"- Consensus DMRs (|Δβ|≥{args.min_abs_delta}, q<{args.fdr}, ≥{args.min_types} type): "
        f"**{len(dmr_probes)}** probes → **{len(genes)}** genes",
        "",
        "## Per-type DMR counts",
        "",
        per_type.to_string(index=False),
        "",
    ]
    (out / "TN_DMR.md").write_text("\n".join(md) + "\n")
    print(json.dumps({k: summary[k] for k in summary if k != "per_type"}, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
