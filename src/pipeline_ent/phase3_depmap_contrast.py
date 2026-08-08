#!/usr/bin/env python3
"""Phase 3: DepMap CRISPR dependency contrast for E-NT residual candidates.

Compares mean Chronos gene-effect scores for:
  - E-NT residual-candidate genes
  - lineage-dominated / background gene controls (from non-candidate probes)
  - optional random genome background from DepMap matrix columns

More negative gene effect = stronger dependency/essentiality.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
DEPMAP = ROOT / "data" / "ent_pancan33" / "external" / "depmap"
GENES = (
    ROOT
    / "science"
    / "epigenetic_buffer"
    / "phase1"
    / "depmap_prep_purity"
    / "residual_candidate_gene_symbols.txt"
)
PROBE_RESULTS = (
    ROOT
    / "science"
    / "epigenetic_buffer"
    / "phase1"
    / "ent_residual_mut_purity"
    / "probe_ent_results.csv"
)
ANNO = (
    ROOT
    / "data"
    / "ent_pancan33"
    / "external"
    / "HM450.hg38.manifest.gencode.v36.tsv"
)
TN_DMR_GENES = (
    ROOT
    / "science"
    / "epigenetic_buffer"
    / "phase1"
    / "tn_dmr"
    / "tn_dmr_gene_symbols.txt"
)
TN_DMR_LIMMA_GENES = (
    ROOT
    / "science"
    / "epigenetic_buffer"
    / "phase1"
    / "tn_dmr_limma"
    / "tn_limma_dmr_gene_symbols.txt"
)
COND_REMAIN_GENES = (
    ROOT
    / "science"
    / "epigenetic_buffer"
    / "phase1"
    / "tn_dmr_conditioned"
    / "conditioned_remaining_gene_symbols.txt"
)
OUT = ROOT / "science" / "epigenetic_buffer" / "phase3"


def _parse_gene_effect_columns(cols: list[str]) -> dict[str, str]:
    """Map gene symbol -> column name. DepMap uses 'SYMBOL (ENTREZ)'."""
    out = {}
    for c in cols:
        if c in {"ModelID", "model_id"}:
            continue
        sym = str(c).split(" ")[0].strip()
        if sym:
            out[sym] = c
    return out


def load_control_genes(n: int, seed: int = 42) -> list[str]:
    """Lineage-dominated, non-residual-candidate probes → genes as control set."""
    probes = pd.read_csv(PROBE_RESULTS)
    ctrl = probes[(probes["lineage_dominated"]) & (~probes["residual_candidate"])]
    if ctrl.empty:
        ctrl = probes[~probes["residual_candidate"]].nsmallest(2000, "frac_residual")
    anno = pd.read_csv(ANNO, sep="\t")
    id_col = "probeID" if "probeID" in anno.columns else anno.columns[0]
    gene_col = "genesUniq" if "genesUniq" in anno.columns else "geneNames"
    anno = anno[[id_col, gene_col]].rename(columns={id_col: "probe", gene_col: "genes"})
    merged = ctrl.merge(anno, on="probe", how="left")
    genes = []
    for g in merged["genes"].dropna().astype(str):
        for part in g.replace(",", ";").split(";"):
            part = part.strip()
            if part:
                genes.append(part)
    genes = sorted(set(genes))
    rng = np.random.RandomState(seed)
    if len(genes) > n:
        genes = list(rng.choice(genes, size=n, replace=False))
    return genes


def load_dmr_proxy_genes(n: int, seed: int = 42) -> list[str]:
    """Standard DMR proxy: top-decile lineage R² probes that are not residual candidates."""
    probes = pd.read_csv(PROBE_RESULTS)
    cut = probes["frac_lineage"].quantile(0.9)
    dmr = probes[(probes["frac_lineage"] >= cut) & (~probes["residual_candidate"])]
    anno = pd.read_csv(ANNO, sep="\t")
    id_col = "probeID" if "probeID" in anno.columns else anno.columns[0]
    gene_col = "genesUniq" if "genesUniq" in anno.columns else "geneNames"
    anno = anno[[id_col, gene_col]].rename(columns={id_col: "probe", gene_col: "genes"})
    merged = dmr.merge(anno, on="probe", how="left")
    genes = []
    for g in merged["genes"].dropna().astype(str):
        for part in g.replace(",", ";").split(";"):
            part = part.strip()
            if part:
                genes.append(part)
    genes = sorted(set(genes))
    rng = np.random.RandomState(seed)
    if len(genes) > n:
        genes = list(rng.choice(genes, size=n, replace=False))
    return genes


def load_tn_dmr_genes(path: Path, n: int | None, seed: int = 42) -> list[str]:
    """Tumor–normal Welch/BH DMR genes from phase1_tumor_normal_dmr.py."""
    if not path.exists():
        return []
    genes = [g.strip() for g in path.read_text().splitlines() if g.strip()]
    # Exclude residual candidates so the control set is non-overlapping
    cand = {
        g.strip()
        for g in GENES.read_text().splitlines()
        if g.strip()
    }
    genes = [g for g in genes if g not in cand]
    if n is not None and len(genes) > n:
        rng = np.random.RandomState(seed)
        genes = list(rng.choice(genes, size=n, replace=False))
    return sorted(genes)


def mean_dependency(ge: pd.DataFrame, colmap: dict[str, str], genes: list[str]) -> pd.Series:
    vals = {}
    for g in genes:
        col = colmap.get(g)
        if col is None or col not in ge.columns:
            continue
        vals[g] = float(ge[col].astype(float).mean(skipna=True))
    return pd.Series(vals, name="mean_gene_effect")


def main():
    p = argparse.ArgumentParser(description="Phase 3 DepMap contrast")
    p.add_argument("--gene-effect", type=Path, default=DEPMAP / "CRISPRGeneEffect.csv")
    p.add_argument("--candidate-genes", type=Path, default=GENES)
    p.add_argument("--tn-dmr-genes", type=Path, default=TN_DMR_GENES)
    p.add_argument("--tn-dmr-limma-genes", type=Path, default=TN_DMR_LIMMA_GENES)
    p.add_argument("--conditioned-remain-genes", type=Path, default=COND_REMAIN_GENES)
    p.add_argument("--n-controls", type=int, default=3000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if not args.gene_effect.exists():
        raise FileNotFoundError(
            f"Missing {args.gene_effect}. Download DepMap CRISPRGeneEffect.csv first."
        )

    print("Loading CRISPRGeneEffect...", flush=True)
    ge = pd.read_csv(args.gene_effect, low_memory=False)
    if ge.columns[0] not in {"ModelID", "model_id"}:
        ge = ge.rename(columns={ge.columns[0]: "ModelID"})
    colmap = _parse_gene_effect_columns(list(ge.columns))
    print(f"  models={len(ge)} genes_in_matrix={len(colmap)}", flush=True)

    cand_genes = [
        g.strip()
        for g in args.candidate_genes.read_text().splitlines()
        if g.strip()
    ]
    ctrl_genes = load_control_genes(args.n_controls, args.seed)
    dmr_proxy_genes = load_dmr_proxy_genes(args.n_controls, args.seed)
    tn_dmr_genes = load_tn_dmr_genes(args.tn_dmr_genes, args.n_controls, args.seed)
    tn_limma_genes = load_tn_dmr_genes(args.tn_dmr_limma_genes, args.n_controls, args.seed)
    cond_remain_genes = load_tn_dmr_genes(
        args.conditioned_remain_genes, args.n_controls, args.seed
    )
    cand_set = set(cand_genes)
    # Intersection arm: residual candidates ∩ conditioned-remaining DMR genes (no exclusion)
    if args.conditioned_remain_genes.exists():
        cond_all = [
            g.strip()
            for g in args.conditioned_remain_genes.read_text().splitlines()
            if g.strip()
        ]
        intersect_genes = sorted(cand_set & set(cond_all))
    else:
        intersect_genes = []

    cand_scores = mean_dependency(ge, colmap, cand_genes)
    ctrl_scores = mean_dependency(ge, colmap, ctrl_genes)
    dmr_proxy_scores = mean_dependency(ge, colmap, dmr_proxy_genes)
    tn_dmr_scores = mean_dependency(ge, colmap, tn_dmr_genes) if tn_dmr_genes else pd.Series(dtype=float)
    tn_limma_scores = (
        mean_dependency(ge, colmap, tn_limma_genes) if tn_limma_genes else pd.Series(dtype=float)
    )
    cond_scores = (
        mean_dependency(ge, colmap, cond_remain_genes) if cond_remain_genes else pd.Series(dtype=float)
    )
    intersect_scores = (
        mean_dependency(ge, colmap, intersect_genes) if intersect_genes else pd.Series(dtype=float)
    )

    bg_cols = [c for c in ge.columns if c != "ModelID"]
    bg_means = ge[bg_cols].astype(float).mean(axis=0)
    bg_scores = pd.Series(
        {str(c).split(" ")[0]: float(v) for c, v in bg_means.items()},
        name="mean_gene_effect",
    )

    def summarize(a: pd.Series, b: pd.Series, label_a: str, label_b: str):
        a = a.dropna()
        b = b.dropna()
        if len(a) == 0 or len(b) == 0:
            return {
                f"n_{label_a}": int(len(a)),
                f"n_{label_b}": int(len(b)),
                "delta_mean": None,
                "p_one_sided_less": None,
                "error": "empty_group",
            }
        u = stats.mannwhitneyu(a.values, b.values, alternative="less")
        return {
            f"n_{label_a}": int(len(a)),
            f"n_{label_b}": int(len(b)),
            f"mean_{label_a}": float(a.mean()),
            f"mean_{label_b}": float(b.mean()),
            f"median_{label_a}": float(a.median()),
            f"median_{label_b}": float(b.median()),
            "delta_mean": float(a.mean() - b.mean()),
            "mannwhitney_u": float(u.statistic),
            "p_one_sided_less": float(u.pvalue),
        }

    vs_ctrl = summarize(cand_scores, ctrl_scores, "residual_candidates", "lineage_controls")
    vs_dmr_proxy = summarize(cand_scores, dmr_proxy_scores, "residual_candidates", "dmr_proxy_controls")
    vs_tn_dmr = (
        summarize(cand_scores, tn_dmr_scores, "residual_candidates", "tn_dmr_controls")
        if len(tn_dmr_scores)
        else None
    )
    vs_tn_limma = (
        summarize(cand_scores, tn_limma_scores, "residual_candidates", "tn_limma_controls")
        if len(tn_limma_scores)
        else None
    )
    vs_cond = (
        summarize(cand_scores, cond_scores, "residual_candidates", "conditioned_remain_controls")
        if len(cond_scores)
        else None
    )
    vs_bg = summarize(cand_scores, bg_scores, "residual_candidates", "genome_background")
    # Descriptive: intersect arm mean vs raw DMR mean (not a primary MW test group size issue)
    intersect_summary = None
    if len(intersect_scores):
        intersect_summary = {
            "n_intersect_scored": int(intersect_scores.notna().sum()),
            "mean_intersect": float(intersect_scores.mean()),
            "median_intersect": float(intersect_scores.median()),
        }

    OUT.mkdir(parents=True, exist_ok=True)
    cand_scores.sort_values().to_csv(OUT / "residual_candidate_depmap_scores.csv", header=True)
    ctrl_scores.sort_values().to_csv(OUT / "lineage_control_depmap_scores.csv", header=True)
    dmr_proxy_scores.sort_values().to_csv(OUT / "dmr_proxy_control_depmap_scores.csv", header=True)
    if len(tn_dmr_scores):
        tn_dmr_scores.sort_values().to_csv(OUT / "tn_dmr_control_depmap_scores.csv", header=True)
    if len(tn_limma_scores):
        tn_limma_scores.sort_values().to_csv(
            OUT / "tn_limma_dmr_control_depmap_scores.csv", header=True
        )
    if len(cond_scores):
        cond_scores.sort_values().to_csv(
            OUT / "conditioned_remain_control_depmap_scores.csv", header=True
        )
    if len(intersect_scores):
        intersect_scores.sort_values().to_csv(
            OUT / "residual_intersect_conditioned_depmap_scores.csv", header=True
        )

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "phase": 3,
        "depmap_release": "24Q4_figshare_27993248",
        "depmap_file": str(args.gene_effect.relative_to(ROOT)),
        "candidate_gene_list": str(args.candidate_genes.relative_to(ROOT)),
        "n_candidate_genes_input": len(cand_genes),
        "n_candidate_genes_scored": int(cand_scores.notna().sum()),
        "n_control_genes_scored": int(ctrl_scores.notna().sum()),
        "n_dmr_proxy_genes_scored": int(dmr_proxy_scores.notna().sum()),
        "n_tn_dmr_genes_input": len(tn_dmr_genes),
        "n_tn_dmr_genes_scored": int(tn_dmr_scores.notna().sum()) if len(tn_dmr_scores) else 0,
        "n_tn_limma_genes_input": len(tn_limma_genes),
        "n_tn_limma_genes_scored": (
            int(tn_limma_scores.notna().sum()) if len(tn_limma_scores) else 0
        ),
        "n_conditioned_remain_genes_input": len(cond_remain_genes),
        "n_conditioned_remain_genes_scored": (
            int(cond_scores.notna().sum()) if len(cond_scores) else 0
        ),
        "n_residual_intersect_conditioned_input": len(intersect_genes),
        "intersect_arm": intersect_summary,
        "vs_lineage_controls": vs_ctrl,
        "vs_dmr_proxy_controls": vs_dmr_proxy,
        "vs_tn_dmr_controls": vs_tn_dmr,
        "vs_tn_limma_controls": vs_tn_limma,
        "vs_conditioned_remain_controls": vs_cond,
        "vs_genome_background": vs_bg,
        "control_definitions": {
            "lineage_controls": "genes from lineage-dominated, non-residual-candidate probes",
            "dmr_proxy_controls": (
                "genes from top-decile frac_lineage probes excluding residual candidates "
                "(proxy for conventional lineage DMRs)"
            ),
            "tn_dmr_controls": (
                "genes from tumor vs Solid Tissue Normal Welch/BH DMR probes "
                "(phase1/tn_dmr/; excludes residual-candidate genes)"
            ),
            "tn_limma_controls": (
                "genes from tumor vs Solid Tissue Normal limma/eBayes M-value DMR probes "
                "(phase1/tn_dmr_limma/; excludes residual-candidate genes)"
            ),
            "conditioned_remain_controls": (
                "genes from type+purity-conditioned TN-DMR remainers among raw Welch "
                "consensus (phase1/tn_dmr_conditioned/; excludes residual-candidate genes)"
            ),
        },
        "interpretation": (
            "More negative mean gene effect = stronger CRISPR dependency. "
            "Primary punchline: residual candidates vs raw TN-DMR and vs conditioned-remaining. "
            "Freeze DepMap release + DMR definition before manuscript claims."
        ),
    }
    with open(OUT / "phase3_depmap_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    md = [
        "# Phase 3 — DepMap CRISPR dependency contrast",
        "",
        f"DepMap release: **24Q4** | Candidates scored: **{summary['n_candidate_genes_scored']}** / {summary['n_candidate_genes_input']}",
        "",
        "## vs lineage-dominated controls",
        "",
        f"- Mean gene effect (candidates): **{vs_ctrl['mean_residual_candidates']:.4f}**",
        f"- Mean gene effect (controls): **{vs_ctrl['mean_lineage_controls']:.4f}**",
        f"- Δ mean: **{vs_ctrl['delta_mean']:.4f}**",
        f"- Mann–Whitney one-sided p: **{vs_ctrl['p_one_sided_less']:.3e}**",
        "",
        "## vs DMR-proxy controls (top-decile lineage probes)",
        "",
        f"- Mean gene effect (DMR proxy): **{vs_dmr_proxy['mean_dmr_proxy_controls']:.4f}**",
        f"- Δ mean: **{vs_dmr_proxy['delta_mean']:.4f}**",
        f"- Mann–Whitney one-sided p: **{vs_dmr_proxy['p_one_sided_less']:.3e}**",
        "",
    ]
    if vs_tn_dmr and vs_tn_dmr.get("delta_mean") is not None:
        md += [
            "## vs tumor–normal Welch/BH DMR controls",
            "",
            f"- Mean gene effect (TN-DMR): **{vs_tn_dmr['mean_tn_dmr_controls']:.4f}**",
            f"- Δ mean: **{vs_tn_dmr['delta_mean']:.4f}**",
            f"- Mann–Whitney one-sided p: **{vs_tn_dmr['p_one_sided_less']:.3e}**",
            f"- Genes scored: **{vs_tn_dmr['n_tn_dmr_controls']}** (from `{args.tn_dmr_genes.name}`)",
            "",
        ]
    else:
        md += [
            "## vs tumor–normal Welch/BH DMR controls",
            "",
            "- Not available (run `phase1_tumor_normal_dmr.py` first).",
            "",
        ]
    if vs_tn_limma and vs_tn_limma.get("delta_mean") is not None:
        md += [
            "## vs tumor–normal limma/eBayes DMR controls",
            "",
            f"- Mean gene effect (TN-limma): **{vs_tn_limma['mean_tn_limma_controls']:.4f}**",
            f"- Δ mean: **{vs_tn_limma['delta_mean']:.4f}**",
            f"- Mann–Whitney one-sided p: **{vs_tn_limma['p_one_sided_less']:.3e}**",
            f"- Genes scored: **{vs_tn_limma['n_tn_limma_controls']}** "
            f"(from `{args.tn_dmr_limma_genes.name}`)",
            "",
        ]
    if vs_cond and vs_cond.get("delta_mean") is not None:
        md += [
            "## vs type+purity-conditioned remaining DMR controls (punchline)",
            "",
            f"- Mean gene effect (conditioned remain): **{vs_cond['mean_conditioned_remain_controls']:.4f}**",
            f"- Δ mean: **{vs_cond['delta_mean']:.4f}**",
            f"- Mann–Whitney one-sided p: **{vs_cond['p_one_sided_less']:.3e}**",
            f"- Genes scored: **{vs_cond['n_conditioned_remain_controls']}**",
            "",
        ]
    if intersect_summary:
        md += [
            "## Residual ∩ conditioned-remaining (descriptive)",
            "",
            f"- Genes scored: **{intersect_summary['n_intersect_scored']}**",
            f"- Mean gene effect: **{intersect_summary['mean_intersect']:.4f}**",
            "",
        ]
    md += [
        "## vs genome-wide DepMap background",
        "",
        f"- Mean gene effect (background): **{vs_bg['mean_genome_background']:.4f}**",
        f"- Δ mean: **{vs_bg['delta_mean']:.4f}**",
        f"- Mann–Whitney one-sided p: **{vs_bg['p_one_sided_less']:.3e}**",
        "",
        "> Stacked punchline: residual candidates vs raw TN-DMR and vs "
        "type+purity-conditioned remaining DMRs (NEUTRALITY_ESTIMAND.md).",
        "",
    ]
    (OUT / "PHASE3_DEPMAP.md").write_text("\n".join(md) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
