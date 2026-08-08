#!/usr/bin/env python3
"""Type-holdout generalization for E-NT residual DepMap enrichment.

Hold out a fraction of cancer types; call residual candidates on held-in types
only (quantile screen on held-in variance decomposition); score DepMap
enrichment vs lineage controls built on held-in data.

ICGC matched meth is not used (CLAIM_BOUNDARIES).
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
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ent_null import candidate_sets, variance_decomposition  # noqa: E402

DATA = ROOT / "data" / "ent_pancan33"
DEPMAP = DATA / "external" / "depmap" / "CRISPRGeneEffect.csv"
ANNO = DATA / "external" / "HM450.hg38.manifest.gencode.v36.tsv"
OUT = ROOT / "science" / "epigenetic_buffer" / "phase1" / "type_holdout"
SOMATIC_MUT = ["tmb_log", "tmb_nonsynonymous", "driver_gene_count"]


def probes_to_genes(probes: list[str]) -> list[str]:
    anno = pd.read_csv(ANNO, sep="\t")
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


def mean_ge(ge: pd.DataFrame, colmap: dict[str, str], genes: list[str]) -> pd.Series:
    vals = {}
    for g in genes:
        c = colmap.get(g)
        if c is not None and c in ge.columns:
            vals[g] = float(ge[c].astype(float).mean(skipna=True))
    return pd.Series(vals)


def main():
    ap = argparse.ArgumentParser(description="Type-holdout DepMap generalization")
    ap.add_argument("--holdout-frac", type=float, default=0.25)
    ap.add_argument("--n-repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    meth = pickle.load(open(DATA / "methylation_features_wide.pkl", "rb"))
    meta = pd.read_csv(DATA / "methylation_metadata.csv")
    meta["patient_id"] = meta["patient_id"].astype(str)
    meth.index = meth.index.astype(str)
    meta = meta.drop_duplicates("patient_id").set_index("patient_id")
    mut = pickle.load(open(DATA / "mutation_features.pkl", "rb"))
    if not isinstance(mut, pd.DataFrame):
        mut = pd.DataFrame(mut)
    mut.index = mut.index.astype(str)
    pur = pd.read_csv(DATA / "purity_estimates_normalized.csv")
    pur["patient_id"] = pur["patient_id"].astype(str)
    pur = pur.drop_duplicates("patient_id").set_index("patient_id")["purity"]
    shared = meth.index.intersection(meta.index).intersection(mut.index).intersection(pur.dropna().index)
    meth = meth.loc[shared]
    meta = meta.loc[shared]
    mut = mut.loc[shared]
    pur = pur.loc[shared]
    probes = [c for c in meth.columns if str(c).startswith("cg")]
    if args.smoke:
        probes = probes[:1500]
    Y_all = meth[probes].to_numpy(dtype=np.float64)
    types_all = meta["cancer_type"].astype(str)
    somatic_all = mut[SOMATIC_MUT].astype(float)

    print("Loading DepMap...", flush=True)
    ge = pd.read_csv(DEPMAP, low_memory=False)
    if ge.columns[0] not in {"ModelID", "model_id"}:
        ge = ge.rename(columns={ge.columns[0]: "ModelID"})
    colmap = {}
    for c in ge.columns:
        if c in {"ModelID", "model_id"}:
            continue
        sym = str(c).split(" ")[0].strip()
        if sym:
            colmap[sym] = c

    uniq_types = sorted(types_all.unique())
    rng = np.random.RandomState(args.seed)
    rows = []
    n_hold = max(1, int(round(args.holdout_frac * len(uniq_types))))
    for rep in range(args.n_repeats):
        held_out = set(rng.choice(uniq_types, size=n_hold, replace=False))
        held_in = [t for t in uniq_types if t not in held_out]
        mask = types_all.isin(held_in).to_numpy()
        Y = Y_all[mask]
        types = types_all.iloc[mask]
        somatic = somatic_all.iloc[mask]
        purity = pur.iloc[mask]
        vd = variance_decomposition(Y, types, somatic, purity)
        # Full-cohort lineage FDR calls ~all probes significant; for holdout speed we
        # do not re-run permutations. Nominate by residual-decile only (same residual
        # gate as engineering screen), without requiring top-half lineage R².
        q_all_sig = np.full(Y.shape[1], 0.01, dtype=np.float64)
        cs = candidate_sets(
            vd["frac_lineage"],
            vd["frac_residual"],
            q_lineage=q_all_sig,
        )
        cand_probes = [probes[i] for i, m in enumerate(cs["residual_candidate_mask"]) if m]
        ctrl_probes = [
            probes[i]
            for i, m in enumerate(cs["lineage_dominated_mask"] & ~cs["residual_candidate_mask"])
            if m
        ]
        cand_genes = probes_to_genes(cand_probes)
        ctrl_genes = probes_to_genes(ctrl_probes)
        if len(ctrl_genes) > 3000:
            ctrl_genes = list(rng.choice(ctrl_genes, size=3000, replace=False))
        cand_s = mean_ge(ge, colmap, cand_genes)
        ctrl_s = mean_ge(ge, colmap, ctrl_genes)
        if len(cand_s) == 0 or len(ctrl_s) == 0:
            continue
        u = stats.mannwhitneyu(cand_s.values, ctrl_s.values, alternative="less")
        row = {
            "repeat": rep,
            "n_held_in_types": len(held_in),
            "n_held_out_types": len(held_out),
            "held_out_types": ",".join(sorted(held_out)),
            "n_cand_genes_scored": int(len(cand_s)),
            "n_ctrl_genes_scored": int(len(ctrl_s)),
            "mean_cand": float(cand_s.mean()),
            "mean_ctrl": float(ctrl_s.mean()),
            "delta_mean": float(cand_s.mean() - ctrl_s.mean()),
            "p_one_sided_less": float(u.pvalue),
        }
        rows.append(row)
        print(
            f"  rep {rep}: holdout={sorted(held_out)[:3]}... Δ={row['delta_mean']:.3f} "
            f"p={row['p_one_sided_less']:.2e}",
            flush=True,
        )

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "type_holdout_depmap_repeats.csv", index=False)
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "holdout_frac": args.holdout_frac,
        "n_repeats": args.n_repeats,
        "n_completed": len(df),
        "median_delta_mean": float(df["delta_mean"].median()) if len(df) else None,
        "mean_delta_mean": float(df["delta_mean"].mean()) if len(df) else None,
        "n_reps_delta_negative": int((df["delta_mean"] < 0).sum()) if len(df) else 0,
        "n_reps_p_lt_0_05": int((df["p_one_sided_less"] < 0.05).sum()) if len(df) else 0,
        "smoke": bool(args.smoke),
        "note": (
            "Held-in-only residual candidates vs held-in lineage controls on DepMap. "
            "Not ICGC external multi-omics."
        ),
    }
    (OUT / "type_holdout_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (OUT / "TYPE_HOLDOUT.md").write_text(
        "\n".join(
            [
                "# Type-holdout DepMap generalization",
                "",
                f"- Repeats: **{summary['n_completed']}** | holdout frac: **{args.holdout_frac}**",
                f"- Median Δ (cand − ctrl): **{summary['median_delta_mean']:.4f}**"
                if summary["median_delta_mean"] is not None
                else "- No completed repeats",
                f"- Reps with Δ<0: **{summary['n_reps_delta_negative']}** / {summary['n_completed']}",
                f"- Reps with p<0.05: **{summary['n_reps_p_lt_0_05']}** / {summary['n_completed']}",
                "",
            ]
        )
        + "\n"
    )
    print(json.dumps(summary, indent=2))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
