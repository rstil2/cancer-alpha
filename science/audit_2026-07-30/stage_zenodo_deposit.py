#!/usr/bin/env python3
"""Stage a Zenodo-ready deposit from audited artifacts (no upload)."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUDIT = Path(__file__).resolve().parent
OUT = AUDIT / "zenodo_staging"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    copies = []

    # Small JSON/CSV manifests and audited results (safe to stage)
    for src in [
        ROOT / "data" / "real_model_results" / "model_results.json",
        ROOT / "data" / "real_model_results" / "dataset_info.json",
        ROOT / "data" / "real_model_results" / "feature_names.json",
        ROOT / "data" / "real_model_results" / "expression_gene_names.csv",
        ROOT / "data" / "real_model_results" / "methylation_probe_names.csv",
        ROOT / "data" / "real_model_results" / "expression_metadata.csv",
        ROOT / "data" / "study1_results" / "model_results.json",
        ROOT / "data" / "study1_results" / "canonical_patient_manifest.json",
        ROOT / "data" / "study1_results" / "dataset_info.json",
        ROOT / "data" / "study1_results" / "labels.csv",
        ROOT / "data" / "study1_results" / "external_validation_results.json",
        AUDIT / "reruns" / "study2" / "leakage_aware_results.json",
        AUDIT / "reruns" / "study2" / "predictions.json",
        AUDIT / "reruns" / "study2" / "train_patient_ids.json",
        AUDIT / "reruns" / "study2" / "test_patient_ids.json",
        AUDIT / "reruns" / "study2_leakage_free" / "leakage_free_summary.json",
        AUDIT / "reruns" / "study2_leakage_free" / "predictions.json",
        AUDIT / "reruns" / "study2_leakage_free" / "train_patient_ids.json",
        AUDIT / "reruns" / "study2_leakage_free" / "test_patient_ids.json",
        AUDIT / "reruns" / "study2_leakage_free" / "STUDY2_LEAKAGE_FREE.md",
        AUDIT / "reruns" / "study1" / "study1_audited_results.json",
        AUDIT / "claims" / "claim_registry.json",
        AUDIT / "claims" / "citation_verification_curated.json",
        AUDIT / "provenance" / "SHA256SUMS.txt",
        AUDIT / "AUDIT_REPORT.md",
        ROOT / "data" / "real_model_results_leakage_free" / "leakage_free_summary.json",
        ROOT / "data" / "real_model_results_leakage_free" / "selected_genes.json",
        ROOT / "data" / "real_model_results_leakage_free" / "selected_probes.json",
        ROOT / "requirements-pipeline.txt",
    ]:
        if src.exists():
            dst = OUT / "files" / src.name
            # avoid collisions
            parent = src.parent.name
            if parent in {
                "study2", "study1", "study2_leakage_free",
                "real_model_results", "study1_results", "real_model_results_leakage_free",
                "claims",
            }:
                dst = OUT / "files" / f"{parent}__{src.name}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copies.append(dst)

    # Large pickles: record paths + hashes for author to attach manually
    large = [
        ROOT / "data" / "real_model_results" / "expression_features_wide.pkl",
        ROOT / "data" / "real_model_results" / "methylation_features_wide.pkl",
        ROOT / "data" / "real_model_results" / "expression_features.pkl",
        ROOT / "data" / "real_model_results" / "methylation_features.pkl",
        ROOT / "data" / "real_model_results" / "mutation_features.pkl",
        ROOT / "data" / "study1_results" / "features_110.pkl",
    ]
    large_meta = []
    for p in large:
        if p.exists():
            large_meta.append({
                "path": str(p.relative_to(ROOT)),
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
                "staging_note": "Hash recorded; copy into Zenodo upload set at deposit time.",
            })

    checksums = []
    for p in copies:
        checksums.append(f"{sha256_file(p)}  {p.relative_to(OUT)}")

    (OUT / "SHA256SUMS.txt").write_text("\n".join(checksums) + "\n")
    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "title": "Oncura / cancer-alpha audited Study 1–2 artifacts (CMPB rebuild)",
        "related_manuscript": "Withdrawn CMPB-D-26-05600; rebuilt audited package",
        "creators": [{"name": "Stillwell, R. Craig", "affiliation": "Independent Scholar"}],
        "license": "CC-BY-4.0 for documentation; TCGA data remain under original access terms",
        "staged_files": [str(p.relative_to(OUT)) for p in copies],
        "large_matrices_to_attach": large_meta,
        "upload_checklist": [
            "Attach large_matrices_to_attach pickles",
            "Upload SHA256SUMS.txt",
            "Link GitHub commit hash after push",
            "Do not include reproducibility_package/ or manuscripts/zenodo/ 96.5% materials",
        ],
    }
    (OUT / "zenodo_metadata.json").write_text(json.dumps(meta, indent=2))
    (OUT / "README.md").write_text(
        "# Zenodo staging (not yet uploaded)\n\n"
        "Small audited JSON/CSV/docs are copied under `files/`.\n"
        "Large feature pickles are checksummed in `zenodo_metadata.json` — attach them at deposit time.\n"
    )
    print(f"Staged {len(copies)} files; {len(large_meta)} large matrices hashed")
    print(OUT)


if __name__ == "__main__":
    main()
