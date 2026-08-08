#!/usr/bin/env python3
"""Local cis somatic density for E-NT M term (gene-overlapping mutations).

Global TMB explains ~0.4% of probe variance. This scaffold tests whether
mutations in genes overlapping each CpG explain more incremental R².

Steps:
  1. Parse tumor MAFs for expr∩meth∩mut patients → gene nonsyn counts
  2. Map HM450 probes → genes (Zhou GENCODE annotation)
  3. Per probe: cis = log1p(sum of overlapping-gene mutation counts)
  4. Probe-wise OLS: compare incremental R² of global TMB vs cis

Method note: cis-genic counts (not genomic window). Window density can follow.
"""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
import sys
from collections import Counter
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
OUT = ROOT / "science" / "epigenetic_buffer" / "phase1" / "cis_somatic"


def parse_maf_gene_counts(filepath: Path) -> tuple[Counter, str | None]:
    open_fn = gzip.open if str(filepath).endswith(".gz") else open
    mode = "rt" if str(filepath).endswith(".gz") else "r"
    counts: Counter = Counter()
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
                gene = row.get("Hugo_Symbol", "")
                vc = row.get("Variant_Classification", "")
                if gene and vc in NONSYNONYMOUS_TYPES:
                    counts[gene] += 1
    except Exception as e:
        print(f"  warn: {filepath}: {e}", flush=True)
        return Counter(), None
    return counts, barcode


def probe_gene_map(anno_path: Path, probes: list[str]) -> dict[str, list[str]]:
    anno = pd.read_csv(anno_path, sep="\t", usecols=["probeID", "genesUniq"])
    anno = anno[anno["probeID"].isin(probes)]
    out: dict[str, list[str]] = {}
    for pid, g in zip(anno["probeID"], anno["genesUniq"]):
        if not isinstance(g, str) or not g.strip():
            out[pid] = []
            continue
        genes = [p.strip() for p in g.replace(",", ";").split(";") if p.strip()]
        out[pid] = genes
    for p in probes:
        out.setdefault(p, [])
    return out


def incremental_r2(Y: np.ndarray, X_base: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Incremental R² from adding covariate z to base design, per probe column of Y."""
    _, resid_base = _fit_multiresponse(X_base, Y)
    r2_base = r2_from_resid(Y, resid_base)
    Z = np.column_stack([X_base, z])
    _, resid_full = _fit_multiresponse(Z, Y)
    r2_full = r2_from_resid(Y, resid_full)
    return np.clip(r2_full - r2_base, 0.0, 1.0)


def main():
    ap = argparse.ArgumentParser(description="Cis-genic somatic density for E-NT")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-probes", type=int, default=None)
    ap.add_argument("--force-reparsemafs", action="store_true")
    ap.add_argument("--output-dir", type=Path, default=OUT)
    args = ap.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    meth = pd.read_pickle(DATA / "methylation_features_wide.pkl")
    mut = pd.read_pickle(DATA / "mutation_features.pkl")
    meta = pd.read_csv(DATA / "expression_metadata.csv")
    labels = dict(zip(meta["patient_id"].astype(str), meta["cancer_type"].astype(str)))
    meth.index = meth.index.astype(str)
    mut.index = mut.index.astype(str)
    ids = sorted(set(meth.index) & set(mut.index) & set(labels))
    print(f"Matched expr∩meth∩mut patients: {len(ids)}", flush=True)

    gene_counts_path = out / "patient_gene_nonsyn_counts.pkl"
    if gene_counts_path.exists() and not args.force_reparsemafs:
        print(f"Reusing {gene_counts_path}", flush=True)
        patient_genes: dict[str, Counter] = pickle.load(open(gene_counts_path, "rb"))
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
        print(f"Parsing {len(maf_map)} MAFs for gene nonsyn counts...", flush=True)
        patient_genes = {}
        for i, (pid, row) in enumerate(maf_map.iterrows()):
            counts, bc = parse_maf_gene_counts(Path(row["local_path"]))
            key = bc if bc in ids else pid
            if key in ids:
                patient_genes[key] = counts
            if (i + 1) % 200 == 0:
                print(f"  {i+1}/{len(maf_map)}", flush=True)
        pickle.dump(patient_genes, open(gene_counts_path, "wb"))
        print(f"  patients with gene counts: {len(patient_genes)}", flush=True)

    # Align to patients present in both meth/mut and gene counts
    ids = [i for i in ids if i in patient_genes]
    types = pd.Series([labels[i] for i in ids], index=ids, name="cancer_type")
    Y_df = meth.loc[ids]
    probes = [c for c in Y_df.columns if str(c).startswith("cg")]
    if args.smoke:
        probes = probes[: min(300, len(probes))]
    elif args.n_probes:
        probes = probes[: args.n_probes]
    Y = Y_df[probes].to_numpy(dtype=np.float64)
    print(f"Probes tested: {len(probes)}", flush=True)

    tmb = mut.loc[ids, "tmb_log"].astype(np.float64).values
    tmb = (tmb - tmb.mean()) / (tmb.std() + 1e-8)

    pmap = probe_gene_map(ANNO, probes)
    cis = np.zeros((len(ids), len(probes)), dtype=np.float64)
    for j, probe in enumerate(probes):
        genes = pmap.get(probe, [])
        if not genes:
            continue
        for i, pid in enumerate(ids):
            c = patient_genes[pid]
            s = sum(c.get(g, 0) for g in genes)
            if s:
                cis[i, j] = np.log1p(s)
    # column-wise standardize non-zero columns
    for j in range(cis.shape[1]):
        col = cis[:, j]
        if col.std() > 0:
            cis[:, j] = (col - col.mean()) / col.std()

    X_l, _ = build_design(types, somatic=None)
    _, resid_l = _fit_multiresponse(X_l, Y)
    r2_l = r2_from_resid(Y, resid_l)

    X_tmb = np.column_stack([X_l, tmb])
    _, resid_tmb = _fit_multiresponse(X_tmb, Y)
    r2_tmb = r2_from_resid(Y, resid_tmb)
    inc_tmb = np.clip(r2_tmb - r2_l, 0.0, 1.0)

    # Probe-wise cis incremental R² (loop; cis differs by probe)
    inc_cis = np.zeros(len(probes), dtype=np.float64)
    inc_both = np.zeros(len(probes), dtype=np.float64)
    print("Fitting probe-wise cis / TMB+cis models...", flush=True)
    for j in range(len(probes)):
        z = cis[:, j]
        if z.std() < 1e-12:
            continue
        Xc = np.column_stack([X_l, z])
        _, rc = _fit_multiresponse(Xc, Y[:, [j]])
        r2c = r2_from_resid(Y[:, [j]], rc)[0]
        inc_cis[j] = max(0.0, float(r2c - r2_l[j]))
        Xb = np.column_stack([X_l, tmb, z])
        _, rb = _fit_multiresponse(Xb, Y[:, [j]])
        r2b = r2_from_resid(Y[:, [j]], rb)[0]
        inc_both[j] = max(0.0, float(r2b - r2_l[j]))
        if (j + 1) % 500 == 0:
            print(f"  {j+1}/{len(probes)}", flush=True)

    results = pd.DataFrame(
        {
            "probe": probes,
            "r2_lineage": r2_l,
            "inc_r2_tmb": inc_tmb,
            "inc_r2_cis": inc_cis,
            "inc_r2_tmb_cis": inc_both,
            "n_genes_annotated": [len(pmap.get(p, [])) for p in probes],
            "frac_patients_cis_nonzero": (cis > 0).mean(axis=0),
        }
    )
    results.to_csv(out / "cis_vs_tmb_probe_r2.csv", index=False)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "method": "cis_genic_nonsyn_log1p_vs_global_tmb_log",
        "n_patients": len(ids),
        "n_probes": len(probes),
        "smoke": bool(args.smoke),
        "mean_inc_r2_tmb": float(inc_tmb.mean()),
        "mean_inc_r2_cis": float(inc_cis.mean()),
        "mean_inc_r2_tmb_cis": float(inc_both.mean()),
        "median_inc_r2_tmb": float(np.median(inc_tmb)),
        "median_inc_r2_cis": float(np.median(inc_cis)),
        "frac_probes_cis_gt_tmb": float((inc_cis > inc_tmb).mean()),
        "note": (
            "Cis = log1p(nonsyn mutations in probe-overlapping genes). "
            "Not genomic-window density. Smoke/engineering comparison of M terms."
        ),
    }
    (out / "cis_somatic_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    md = [
        "# Cis-genic somatic density vs global TMB",
        "",
        f"- Patients: **{len(ids)}** | Probes: **{len(probes)}**" + (" (smoke)" if args.smoke else ""),
        f"- Mean incremental R² (lineage → +TMB): **{100*inc_tmb.mean():.3f}%**",
        f"- Mean incremental R² (lineage → +cis-gene mut): **{100*inc_cis.mean():.3f}%**",
        f"- Mean incremental R² (lineage → +TMB+cis): **{100*inc_both.mean():.3f}%**",
        f"- Fraction probes with cis > TMB incremental R²: **{100*(inc_cis>inc_tmb).mean():.1f}%**",
        "",
        "> Engineering scaffold. Window-based density and full residual re-call pending.",
        "",
    ]
    (out / "CIS_SOMATIC.md").write_text("\n".join(md) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
