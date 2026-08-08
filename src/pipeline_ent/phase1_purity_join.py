#!/usr/bin/env python3
"""E-NT null covariate scaffold: tumor purity join.

Does not invent purity values. Looks for a local table and writes a join-ready
artifact keyed by TCGA patient barcode.

Expected input (any one):
  data/ent_pancan33/purity_estimates.csv
    columns: patient_id, purity  [, purity_source]

  or data/ent_pancan33/TCGA_mastercalls.abs_tables_JSedit.fixed.txt
    (PanCanAtlas ABSOLUTE-style table with 'array' / 'purity' columns)

Usage:
  python src/pipeline_ent/phase1_purity_join.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "ent_pancan33"
META = OUT / "expression_metadata.csv"
CSV_CANDIDATES = [
    OUT / "purity_estimates.csv",
    OUT / "TCGA_mastercalls.abs_tables_JSedit.fixed.txt",
]


def _normalize_patient(x: str) -> str:
    x = str(x)
    if x.startswith("TCGA-"):
        return "-".join(x.split("-")[:3])
    return x


def load_purity() -> pd.DataFrame | None:
    for path in CSV_CANDIDATES:
        if not path.exists():
            continue
        if path.suffix.lower() == ".csv":
            df = pd.read_csv(path)
        else:
            df = pd.read_csv(path, sep="\t")
        cols = {c.lower(): c for c in df.columns}
        pid_col = cols.get("patient_id") or cols.get("array") or cols.get("sample")
        pur_col = cols.get("purity") or cols.get("absolutes.purity") or cols.get("cpe")
        if pid_col is None or pur_col is None:
            print(f"Skip {path.name}: need patient + purity columns (found {list(df.columns)})")
            continue
        out = pd.DataFrame(
            {
                "patient_id": df[pid_col].map(_normalize_patient),
                "purity": pd.to_numeric(df[pur_col], errors="coerce"),
                "purity_source": path.name,
            }
        ).dropna(subset=["purity"])
        out = out.drop_duplicates("patient_id", keep="first")
        return out
    return None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    purity = load_purity()
    status = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "awaiting_input" if purity is None else "joined",
        "candidates_checked": [str(p.relative_to(ROOT)) for p in CSV_CANDIDATES],
        "acquisition_note": (
            "Place PanCanAtlas ABSOLUTE / CPE purity table under data/ent_pancan33/ "
            "as purity_estimates.csv (patient_id,purity) or the ABSOLUTE mastercalls TSV. "
            "Do not fabricate purity values."
        ),
    }

    if purity is None:
        status["n_purity_rows"] = 0
        status["n_joined_to_expression"] = 0
        with open(OUT / "purity_join_status.json", "w") as f:
            json.dump(status, f, indent=2)
        print(json.dumps(status, indent=2))
        print("No purity table found yet — scaffold status written.")
        return

    purity.to_csv(OUT / "purity_estimates_normalized.csv", index=False)
    status["n_purity_rows"] = int(len(purity))

    if META.exists():
        meta = pd.read_csv(META)
        meta["patient_id"] = meta["patient_id"].astype(str)
        joined = meta.merge(purity, on="patient_id", how="left")
        joined.to_csv(OUT / "expression_metadata_with_purity.csv", index=False)
        status["n_joined_to_expression"] = int(joined["purity"].notna().sum())
        status["frac_expression_with_purity"] = float(joined["purity"].notna().mean())

    with open(OUT / "purity_join_status.json", "w") as f:
        json.dump(status, f, indent=2)
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
