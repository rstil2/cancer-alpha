#!/usr/bin/env python3
"""Genomic-window cis somatic density vs global TMB / cis-genic.

For each probe, count nonsynonymous mutations within ±window_bp of the CpG
(hg38 Zhou manifest coordinates), take log1p, and compare mean incremental R²
after lineage to global tmb_log and gene-overlapping cis counts.
"""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "pipeline"))
sys.path.insert(0, str(ROOT / "src" / "pipeline_ent"))
from pancan_config import TUMOR_SAMPLE_TYPES  # noqa: E402
from step3_mutation_features import NONSYNONYMOUS_TYPES  # noqa: E402
from ent_null import build_design, _fit_multiresponse, r2_from_resid  # noqa: E402

DATA = ROOT / "data" / "ent_pancan33"
MAPPING = ROOT / "data" / "file_patient_mapping.csv"
ANNO = DATA / "external" / "HM450.hg38.manifest.gencode.v36.tsv"
OUT = ROOT / "science" / "epigenetic_buffer" / "phase1" / "cis_window"
GENE_COUNTS = (
    ROOT / "science" / "epigenetic_buffer" / "phase1" / "cis_somatic" / "patient_gene_nonsyn_counts.pkl"
)


def parse_maf_positions(filepath: Path) -> tuple[dict[str, list[int]], str | None]:
    open_fn = gzip.open if str(filepath).endswith(".gz") else open
    mode = "rt" if str(filepath).endswith(".gz") else "r"
    by_chrom: dict[str, list[int]] = defaultdict(list)
    barcode = None
    try:
        with open_fn(filepath, mode) as f:
            header = None
            for line in f:
                if line.startswith("#"):
                    continue
                parts = line.strip().split("\t")
                if header is None:
                    header = parts
                    continue
                if len(parts) < len(header):
                    continue
                row = dict(zip(header, parts))
                if barcode is None:
                    bc = row.get("Tumor_Sample_Barcode", "")
                    if bc.startswith("TCGA-"):
                        barcode = "-".join(bc.split("-")[:3])
                vc = row.get("Variant_Classification", "")
                if vc not in NONSYNONYMOUS_TYPES:
                    continue
                chrom = str(row.get("Chromosome", "")).strip()
                if not chrom:
                    continue
                if not chrom.startswith("chr"):
                    chrom = f"chr{chrom}"
                try:
                    pos = int(float(row.get("Start_Position", "nan")))
                except ValueError:
                    continue
                by_chrom[chrom].append(pos)
    except Exception as e:
        print(f"  warn: {filepath}: {e}", flush=True)
        return {}, None
    out = {c: sorted(set(v)) for c, v in by_chrom.items()}
    return out, barcode


def window_counts(
    ids: list[str],
    patient_muts: dict[str, dict[str, np.ndarray]],
    chroms: np.ndarray,
    positions: np.ndarray,
    window_bp: int,
) -> np.ndarray:
    """Return n_patients × n_probes log1p(window mutation counts)."""
    n = len(ids)
    p = len(positions)
    raw = np.zeros((n, p), dtype=np.float32)
    for chrom in sorted(set(chroms.tolist())):
        if not isinstance(chrom, str) or chrom == "nan":
            continue
        idx = np.where(chroms == chrom)[0]
        if len(idx) == 0:
            continue
        pos = positions[idx].astype(np.int64)
        left_q = pos - window_bp
        right_q = pos + window_bp
        for i, pid in enumerate(ids):
            muts = patient_muts.get(pid, {}).get(chrom)
            if muts is None or len(muts) == 0:
                continue
            lo = np.searchsorted(muts, left_q, side="left")
            hi = np.searchsorted(muts, right_q, side="right")
            raw[i, idx] = (hi - lo).astype(np.float32)
    return np.log1p(raw)


def probe_gene_map(anno: pd.DataFrame, probes: list[str]) -> dict[str, list[str]]:
    sub = anno[anno["probeID"].isin(probes)][["probeID", "genesUniq"]]
    out: dict[str, list[str]] = {p: [] for p in probes}
    for pid, g in zip(sub["probeID"], sub["genesUniq"]):
        if isinstance(g, str) and g.strip():
            out[pid] = [x.strip() for x in g.replace(",", ";").split(";") if x.strip()]
    return out


def main():
    ap = argparse.ArgumentParser(description="Genomic-window cis somatic density")
    ap.add_argument("--window-bp", type=int, default=50_000)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-probes", type=int, default=None)
    ap.add_argument("--force-reparse", action="store_true")
    ap.add_argument("--output-dir", type=Path, default=OUT)
    args = ap.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    meth = pd.read_pickle(DATA / "methylation_features_wide.pkl")
    mut = pd.read_pickle(DATA / "mutation_features.pkl")
    meta = pd.read_csv(DATA / "expression_metadata.csv")
    labels = dict(zip(meta["patient_id"].astype(str), meta["cancer_type"].astype(str)))
    meth.index = meth.index.astype(str)
    mut.index = mut.index.astype(str)
    ids = sorted(set(meth.index) & set(mut.index) & set(labels))

    muts_path = out / "patient_nonsyn_positions.pkl"
    if muts_path.exists() and not args.force_reparse:
        print(f"Reusing {muts_path}", flush=True)
        patient_muts_lists = pickle.load(open(muts_path, "rb"))
    else:
        mp = pd.read_csv(MAPPING, low_memory=False)
        maf_map = (
            mp[
                (mp["data_type"] == "mutations")
                & (mp["sample_type"].isin(TUMOR_SAMPLE_TYPES))
                & (mp["has_local_file"] == True)
                & (mp["case_submitter_id"].isin(ids))
            ]
            .drop_duplicates("case_submitter_id", keep="first")
            .set_index("case_submitter_id")
        )
        print(f"Parsing {len(maf_map)} MAFs for genomic positions...", flush=True)
        patient_muts_lists = {}
        for i, (pid, row) in enumerate(maf_map.iterrows()):
            by_chrom, bc = parse_maf_positions(Path(row["local_path"]))
            key = bc if bc in ids else pid
            if key in ids:
                patient_muts_lists[key] = by_chrom
            if (i + 1) % 200 == 0:
                print(f"  {i+1}/{len(maf_map)}", flush=True)
        pickle.dump(patient_muts_lists, open(muts_path, "wb"))

    ids = [i for i in ids if i in patient_muts_lists]
    patient_muts = {
        pid: {c: np.asarray(v, dtype=np.int64) for c, v in d.items()}
        for pid, d in patient_muts_lists.items()
        if pid in ids
    }
    types = pd.Series([labels[i] for i in ids], index=ids, name="cancer_type")
    probes = [c for c in meth.columns if str(c).startswith("cg")]
    if args.smoke:
        probes = probes[: min(400, len(probes))]
    elif args.n_probes:
        probes = probes[: args.n_probes]

    anno = pd.read_csv(ANNO, sep="\t", usecols=["probeID", "CpG_chrm", "CpG_beg", "genesUniq"])
    anno = anno[anno["probeID"].isin(probes)].drop_duplicates("probeID")
    anno = anno.set_index("probeID").reindex(probes)
    chroms = anno["CpG_chrm"].astype(str).values
    positions = pd.to_numeric(anno["CpG_beg"], errors="coerce").fillna(-10**12).astype(np.int64).values
    n_mapped = int(np.sum(positions > 0))
    print(f"Patients={len(ids)} probes={len(probes)} mapped_coords={n_mapped}", flush=True)

    print(f"Computing ±{args.window_bp} bp window counts...", flush=True)
    cis_win = window_counts(ids, patient_muts, chroms, positions, args.window_bp)
    # standardize columns
    for j in range(cis_win.shape[1]):
        col = cis_win[:, j]
        sd = col.std()
        if sd > 0:
            cis_win[:, j] = (col - col.mean()) / sd

    # cis-genic for same probe set (reuse gene counts if available)
    gene_counts = pickle.load(open(GENE_COUNTS, "rb")) if GENE_COUNTS.exists() else {}
    pmap = probe_gene_map(anno.reset_index(), probes)
    cis_gene = np.zeros((len(ids), len(probes)), dtype=np.float64)
    for j, probe in enumerate(probes):
        genes = pmap.get(probe, [])
        if not genes:
            continue
        for i, pid in enumerate(ids):
            c = gene_counts.get(pid)
            if not c:
                continue
            s = sum(c.get(g, 0) for g in genes)
            if s:
                cis_gene[i, j] = np.log1p(s)
    for j in range(cis_gene.shape[1]):
        col = cis_gene[:, j]
        if col.std() > 0:
            cis_gene[:, j] = (col - col.mean()) / col.std()

    Y = meth.loc[ids, probes].to_numpy(dtype=np.float64)
    tmb = mut.loc[ids, "tmb_log"].astype(np.float64).values
    tmb = (tmb - tmb.mean()) / (tmb.std() + 1e-8)

    X_l, _ = build_design(types, somatic=None)
    _, resid_l = _fit_multiresponse(X_l, Y)
    r2_l = r2_from_resid(Y, resid_l)
    X_tmb = np.column_stack([X_l, tmb])
    _, resid_t = _fit_multiresponse(X_tmb, Y)
    r2_t = r2_from_resid(Y, resid_t)
    inc_tmb = np.clip(r2_t - r2_l, 0.0, 1.0)

    inc_win = np.zeros(len(probes))
    inc_gene = np.zeros(len(probes))
    print("Probe-wise incremental R²...", flush=True)
    for j in range(len(probes)):
        yj = Y[:, [j]]
        for arr, dest in ((cis_win, inc_win), (cis_gene, inc_gene)):
            z = arr[:, j]
            if z.std() < 1e-12:
                continue
            X = np.column_stack([X_l, z])
            _, r = _fit_multiresponse(X, yj)
            dest[j] = max(0.0, float(r2_from_resid(yj, r)[0] - r2_l[j]))
        if (j + 1) % 2000 == 0:
            print(f"  {j+1}/{len(probes)}", flush=True)

    results = pd.DataFrame(
        {
            "probe": probes,
            "chrom": chroms,
            "position": positions,
            "inc_r2_tmb": inc_tmb,
            "inc_r2_cis_gene": inc_gene,
            "inc_r2_cis_window": inc_win,
        }
    )
    results.to_csv(out / "cis_window_vs_tmb_probe_r2.csv", index=False)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "method": f"genomic_window_nonsyn_log1p_pm_{args.window_bp}bp",
        "window_bp": args.window_bp,
        "n_patients": len(ids),
        "n_probes": len(probes),
        "n_probes_with_coords": n_mapped,
        "smoke": bool(args.smoke),
        "mean_inc_r2_tmb": float(inc_tmb.mean()),
        "mean_inc_r2_cis_gene": float(inc_gene.mean()),
        "mean_inc_r2_cis_window": float(inc_win.mean()),
        "median_inc_r2_tmb": float(np.median(inc_tmb)),
        "median_inc_r2_cis_gene": float(np.median(inc_gene)),
        "median_inc_r2_cis_window": float(np.median(inc_win)),
        "frac_probes_window_gt_tmb": float((inc_win > inc_tmb).mean()),
        "frac_probes_window_gt_gene": float((inc_win > inc_gene).mean()),
        "elapsed_seconds": time.time() - t0,
    }
    (out / "cis_window_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    md = [
        "# Genomic-window cis somatic density",
        "",
        f"- Window: **±{args.window_bp:,} bp** | patients **{len(ids)}** | probes **{len(probes)}**",
        f"- Mean incremental R² after lineage:",
        f"  - Global TMB: **{100*inc_tmb.mean():.3f}%**",
        f"  - Cis-gene: **{100*inc_gene.mean():.3f}%**",
        f"  - Cis-window: **{100*inc_win.mean():.3f}%**",
        f"- Fraction probes with window > TMB: **{100*(inc_win>inc_tmb).mean():.1f}%**",
        "",
    ]
    (out / "CIS_WINDOW.md").write_text("\n".join(md) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
