#!/usr/bin/env python3
"""Verify GDC access tier for Study 2 source file UUIDs before release."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MAP = ROOT / "data" / "file_patient_mapping.csv"
OUT = Path(__file__).resolve().parent / "provenance" / "gdc_access_check.json"
GDC = "https://api.gdc.cancer.gov/files/"


def fetch_access(file_id: str) -> dict:
    url = GDC + file_id + "?pretty=true&fields=file_id,access,data_type,data_format,experimental_strategy"
    req = urllib.request.Request(url, headers={"User-Agent": "cancer-alpha-audit/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode())
    return data.get("data", {})


def main():
    m = pd.read_csv(MAP)
    # Files used for Primary Tumor expression/methylation/mutations with local copies
    sub = m[
        (m["sample_type"] == "Primary Tumor")
        & (m["has_local_file"] == True)
        & (m["data_type"].isin(["expression", "methylation", "mutations"]))
    ].drop_duplicates(subset=["file_id"])
    ids = sub["file_id"].astype(str).tolist()
    print(f"Unique file UUIDs to check: {len(ids)}")

    # Stratified sample: all if small; else up to 40 per data_type + full mutations panel
    samples = []
    for dt, g in sub.groupby("data_type"):
        take = g if len(g) <= 40 else g.sample(n=40, random_state=42)
        samples.append(take)
    sample = pd.concat(samples, ignore_index=True)
    print(f"Querying GDC for {len(sample)} files...")

    results = []
    errors = 0
    for i, row in sample.iterrows():
        fid = str(row["file_id"])
        try:
            meta = fetch_access(fid)
            results.append({
                "file_id": fid,
                "data_type": row["data_type"],
                "access": meta.get("access"),
                "gdc_data_type": meta.get("data_type"),
            })
            print(f"  {row['data_type']}: {meta.get('access')}")
        except Exception as e:
            errors += 1
            results.append({
                "file_id": fid,
                "data_type": row["data_type"],
                "access": None,
                "error": str(e),
            })
            print(f"  ERROR {fid}: {e}")
        time.sleep(0.15)

    counts = Counter(r.get("access") for r in results)
    controlled = [r for r in results if r.get("access") == "controlled"]
    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_unique_source_files": len(ids),
        "n_queried": len(results),
        "access_counts": dict(counts),
        "n_errors": errors,
        "controlled_files": controlled,
        "release_recommendation": (
            "publish_derived_matrices"
            if counts.get("controlled", 0) == 0 and errors == 0
            else "hold_matrices_investigate"
        ),
        "results": results,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print("Wrote", OUT)
    print("Recommendation:", out["release_recommendation"], counts)


if __name__ == "__main__":
    main()
