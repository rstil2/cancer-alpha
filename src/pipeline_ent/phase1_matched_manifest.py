#!/usr/bin/env python3
"""Emit matched-intersection manifests for E-NT pan-cancer features.

Reads matrices under data/ent_pancan33/ and writes:
  matched_manifest.json — counts, per-type intersections, patient ID lists
  matched_patient_ids_expr_meth_mut.json
  matched_patient_ids_expr_meth.json
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "ent_pancan33"
OUT = SRC


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ids_from_pickle(path: Path) -> set[str]:
    df = pd.read_pickle(path)
    return set(map(str, df.index))


def _ids_from_meta(path: Path) -> dict[str, str]:
    meta = pd.read_csv(path)
    return dict(zip(meta["patient_id"].astype(str), meta["cancer_type"].astype(str)))


def main():
    required = {
        "expression_wide": SRC / "expression_features_wide.pkl",
        "methylation_wide": SRC / "methylation_features_wide.pkl",
        "mutation": SRC / "mutation_features.pkl",
        "expression_metadata": SRC / "expression_metadata.csv",
    }
    optional = {
        "cnv": SRC / "cnv_features.pkl",
    }
    missing = [k for k, p in required.items() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required pancan artifacts: {missing}")

    labels = _ids_from_meta(required["expression_metadata"])
    expr = _ids_from_pickle(required["expression_wide"])
    meth = _ids_from_pickle(required["methylation_wide"])
    mut = _ids_from_pickle(required["mutation"])
    cnv = _ids_from_pickle(optional["cnv"]) if optional["cnv"].exists() else set()

    em = sorted(expr & meth & set(labels))
    emu = sorted(expr & meth & mut & set(labels))
    emuc = sorted(expr & meth & mut & cnv & set(labels)) if cnv else []

    def counts(ids):
        s = pd.Series({i: labels[i] for i in ids if i in labels})
        return s.value_counts().sort_index().to_dict()

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_dir": str(SRC.relative_to(ROOT)),
        "n_expression": len(expr),
        "n_methylation": len(meth),
        "n_mutation": len(mut),
        "n_cnv": len(cnv),
        "n_expr_meth": len(em),
        "n_expr_meth_mut": len(emu),
        "n_expr_meth_mut_cnv": len(emuc),
        "n_cancer_types_expr_meth": len(counts(em)),
        "n_cancer_types_expr_meth_mut": len(counts(emu)),
        "class_counts_expr_meth": counts(em),
        "class_counts_expr_meth_mut": counts(emu),
        "class_counts_expr_meth_mut_cnv": counts(emuc),
        "checksums_sha256": {k: _sha256(p) for k, p in {**required, **optional}.items()},
        "claim_note": (
            "Matched counts are computed from built pancan matrices. "
            "Do not cite >10k until n_expr_meth_mut (or chosen estimand set) exceeds that threshold."
        ),
    }

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "matched_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    with open(OUT / "matched_patient_ids_expr_meth.json", "w") as f:
        json.dump({"patient_ids": em}, f)
    with open(OUT / "matched_patient_ids_expr_meth_mut.json", "w") as f:
        json.dump({"patient_ids": emu}, f)
    if emuc:
        with open(OUT / "matched_patient_ids_expr_meth_mut_cnv.json", "w") as f:
            json.dump({"patient_ids": emuc}, f)

    print(json.dumps({k: manifest[k] for k in manifest if k.startswith("n_")}, indent=2))
    print(f"Wrote {OUT / 'matched_manifest.json'}")


if __name__ == "__main__":
    main()
