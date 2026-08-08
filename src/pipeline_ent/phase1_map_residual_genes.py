#!/usr/bin/env python3
"""Map E-NT residual candidate probes to gene symbols for DepMap Phase 3.

Uses Zhou-lab HM450 hg38 / GENCODE annotation.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ANNO = (
    ROOT
    / "data"
    / "ent_pancan33"
    / "external"
    / "HM450.hg38.manifest.gencode.v36.tsv"
)
DEFAULT_CANDS = (
    ROOT
    / "science"
    / "epigenetic_buffer"
    / "phase1"
    / "ent_residual_mut"
    / "residual_candidate_probes.csv"
)
OUT_DIR = ROOT / "science" / "epigenetic_buffer" / "phase1" / "depmap_prep"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--candidates", type=Path, default=DEFAULT_CANDS)
    p.add_argument("--annotation", type=Path, default=DEFAULT_ANNO)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()

    cands = pd.read_csv(args.candidates)
    anno = pd.read_csv(args.annotation, sep="\t")
    # probeID + genesUniq / geneNames
    id_col = "probeID" if "probeID" in anno.columns else anno.columns[0]
    gene_col = "genesUniq" if "genesUniq" in anno.columns else "geneNames"
    anno = anno[[id_col, gene_col]].rename(columns={id_col: "probe", gene_col: "genes"})
    anno["probe"] = anno["probe"].astype(str)

    merged = cands.merge(anno, on="probe", how="left")
    # Expand multi-gene fields (semicolon or semicolon-separated)
    rows = []
    for _, r in merged.iterrows():
        genes = r.get("genes")
        if pd.isna(genes) or str(genes).strip() in {"", "NA", "nan"}:
            rows.append({**r.to_dict(), "gene": None})
            continue
        for g in str(genes).replace(",", ";").split(";"):
            g = g.strip()
            if g:
                rows.append({**r.to_dict(), "gene": g})
    long = pd.DataFrame(rows)
    gene_level = (
        long.dropna(subset=["gene"])
        .groupby("gene", as_index=False)
        .agg(
            n_probes=("probe", "nunique"),
            mean_frac_residual=("frac_residual", "mean"),
            max_frac_residual=("frac_residual", "max"),
            probes=("probe", lambda s: ";".join(sorted(set(map(str, s))))),
        )
        .sort_values(["max_frac_residual", "n_probes"], ascending=False)
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.out_dir / "residual_candidates_with_genes.csv", index=False)
    gene_level.to_csv(args.out_dir / "residual_candidate_genes.csv", index=False)
    gene_level["gene"].drop_duplicates().to_csv(
        args.out_dir / "residual_candidate_gene_symbols.txt", index=False, header=False
    )

    def _rel(path: Path) -> str:
        path = path.resolve()
        try:
            return str(path.relative_to(ROOT))
        except ValueError:
            return str(path)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_candidate_probes": int(len(cands)),
        "n_probes_with_gene": int(merged["genes"].notna().sum()),
        "n_unique_genes": int(gene_level["gene"].nunique()),
        "annotation": _rel(args.annotation),
        "candidates": _rel(args.candidates),
        "note": (
            "Gene list is a Phase 3 DepMap input candidate set from E-NT residual "
            "screen — not a validated dependency claim."
        ),
    }
    with open(args.out_dir / "depmap_prep_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"Wrote {args.out_dir}")


if __name__ == "__main__":
    main()
