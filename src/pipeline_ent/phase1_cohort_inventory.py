#!/usr/bin/env python3
"""Phase 1 cohort inventory for E-NT scale-up.

Reports what matched multi-omics matrices exist today versus raw pan-cancer
holdings under data/production_tcga/. Does not invent >10k matched counts.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "real_model_results"
PROD = ROOT / "data" / "production_tcga"
OUT = ROOT / "science" / "epigenetic_buffer" / "phase1" / "cohort_inventory.json"
MAP = ROOT / "data" / "file_patient_mapping.csv"


def _count_files(modality: str) -> dict:
    base = PROD / modality
    if not base.exists():
        return {"exists": False, "n_projects": 0, "n_files": 0, "projects": []}
    projects = sorted(p.name for p in base.iterdir() if p.is_dir())
    n_files = sum(1 for p in base.rglob("*") if p.is_file())
    return {
        "exists": True,
        "n_projects": len(projects),
        "n_files": n_files,
        "projects": projects,
    }


def main():
    inventory: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "phase": 1,
        "purpose": "Honest scale inventory for E-NT Phase 1; not a matched >10k claim",
    }

    # Current Study 2 feature matrices
    current = {}
    paths = {
        "expression_wide": SRC / "expression_features_wide.pkl",
        "methylation_wide": SRC / "methylation_features_wide.pkl",
        "mutation": SRC / "mutation_features.pkl",
        "expression_metadata": SRC / "expression_metadata.csv",
    }
    for name, path in paths.items():
        current[name] = {"path": str(path.relative_to(ROOT)), "exists": path.exists()}

    if all(p.exists() for p in paths.values()):
        expr = pd.read_pickle(paths["expression_wide"])
        meth = pd.read_pickle(paths["methylation_wide"])
        mut = pd.read_pickle(paths["mutation"])
        meta = pd.read_csv(paths["expression_metadata"])
        expr.index = expr.index.astype(str)
        meth.index = meth.index.astype(str)
        mut.index = mut.index.astype(str)
        labels = dict(zip(meta["patient_id"].astype(str), meta["cancer_type"].astype(str)))

        e_ids = set(expr.index)
        m_ids = set(meth.index)
        u_ids = set(mut.index)
        labeled = set(labels)

        em = sorted(e_ids & m_ids & labeled)
        emu = sorted(e_ids & m_ids & u_ids & labeled)
        em_labels = pd.Series({p: labels[p] for p in em})
        emu_labels = pd.Series({p: labels[p] for p in emu})

        current.update(
            {
                "expression_shape": list(expr.shape),
                "methylation_shape": list(meth.shape),
                "mutation_shape": list(mut.shape),
                "n_expr_meth_labeled": len(em),
                "n_expr_meth_mut_labeled": len(emu),
                "cancer_types_expr_meth": sorted(em_labels.unique().tolist()),
                "class_counts_expr_meth": em_labels.value_counts().to_dict(),
                "class_counts_expr_meth_mut": emu_labels.value_counts().to_dict(),
                "balanced_156x8_capacity": int(min(156, emu_labels.value_counts().min()))
                if len(emu_labels)
                else 0,
                "note": (
                    "Usable matched feature matrices today are 8 TCGA types. "
                    "Study 2 locked balanced cohort is 156×8=1248 from expr∩meth∩mut."
                ),
            }
        )
    inventory["current_feature_matrices"] = current

    # Mapping coverage
    mapping = {"path": str(MAP.relative_to(ROOT)), "exists": MAP.exists()}
    if MAP.exists():
        mp = pd.read_csv(MAP)
        mapping["n_rows"] = int(len(mp))
        if "project_id" in mp.columns:
            mapping["projects"] = sorted(mp["project_id"].dropna().astype(str).unique().tolist())
            mapping["n_projects"] = len(mapping["projects"])
        elif "cancer_type" in mp.columns:
            mapping["projects"] = sorted(mp["cancer_type"].dropna().astype(str).unique().tolist())
            mapping["n_projects"] = len(mapping["projects"])
        if "has_local_file" in mp.columns:
            local = mp[mp["has_local_file"] == True]  # noqa: E712
            mapping["n_local_matched_rows"] = int(len(local))
            mapping["n_local_patients"] = int(local["case_submitter_id"].nunique()) if "case_submitter_id" in local.columns else None
            if "data_type" in local.columns:
                mapping["local_rows_by_modality"] = {
                    str(k): int(v) for k, v in local["data_type"].value_counts().to_dict().items()
                }
    inventory["file_patient_mapping"] = mapping

    # Raw pan-cancer holdings
    inventory["production_tcga_raw"] = {
        modality: _count_files(modality)
        for modality in ["expression", "methylation", "mutations", "copy_number", "clinical"]
    }

    n_map_projects = mapping.get("n_projects") or 0
    blockers = []
    next_steps = []
    if n_map_projects < 33:
        blockers.append(
            f"file_patient_mapping.csv covers {n_map_projects} projects — expand/remap to 33 types"
        )
        next_steps.append("Expand CANCER_TYPES and re-run src/pipeline/step1_file_mapping.py")
    else:
        next_steps.append("Rebuild wide expr/meth/mut matrices for all 33 projects (step2/2b/3)")
    blockers.extend(
        [
            "Re-run step2 / step2b / step3 over all projects (feature matrices still 8-type)",
            "No CNV feature builder under src/pipeline/",
            "No tumor purity / ABSOLUTE / CPE tables ingested",
            "Local somatic density features not built (only global TMB proxies)",
            "ICGC ARGO meth in-repo is not a real external matched multi-omics set",
        ]
    )
    next_steps.extend(
        [
            "Add CNV feature step + purity join keys",
            "Emit matched-intersection manifest with checksums before any >10k claim",
        ]
    )

    inventory["scale_up_gap"] = {
        "target_matched_n": ">10000",
        "current_matched_multimodal_n": current.get("n_expr_meth_mut_labeled"),
        "current_matched_expr_meth_n": current.get("n_expr_meth_labeled"),
        "mapping_n_projects": n_map_projects,
        "mapping_n_local_patients": mapping.get("n_local_patients"),
        "raw_33type_files_present": all(
            inventory["production_tcga_raw"][m]["n_projects"] == 33
            for m in ["expression", "methylation", "mutations", "copy_number"]
        ),
        "blockers": blockers,
        "next_engineering_steps": next_steps,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(inventory, f, indent=2)
    print(json.dumps(inventory["scale_up_gap"], indent=2))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
