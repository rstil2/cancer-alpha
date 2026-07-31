#!/usr/bin/env python3
"""Stage GitHub Release assets for the Study 2 audit (no upload unless --publish)."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUDIT = Path(__file__).resolve().parent
STAGE = AUDIT / "github_release_staging"
TAG = "v2026.07.30-study2-audit"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--publish", action="store_true", help="Create/publish GitHub Release via gh")
    ap.add_argument("--draft", action="store_true", help="Create as draft release")
    args = ap.parse_args()

    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)

    assets = []
    # Small claim artifacts
    small = [
        ROOT / "data" / "real_model_results_leakage_free" / "leakage_free_summary.json",
        ROOT / "data" / "real_model_results_leakage_free" / "model_results.json",
        ROOT / "data" / "real_model_results_leakage_free" / "predictions.json",
        ROOT / "data" / "real_model_results_leakage_free" / "train_patient_ids.json",
        ROOT / "data" / "real_model_results_leakage_free" / "test_patient_ids.json",
        ROOT / "data" / "real_model_results_leakage_free" / "selected_genes.json",
        ROOT / "data" / "real_model_results_leakage_free" / "selected_probes.json",
        ROOT / "data" / "real_model_results_nested_cv" / "nested_cv_summary.json",
        ROOT / "data" / "real_model_results_nested_cv" / "outer_fold_results.json",
        ROOT / "data" / "real_model_results_nested_cv" / "balanced_patient_ids.json",
        ROOT / "data" / "real_model_results_nested_cv" / "feature_stability.json",
        ROOT / "data" / "real_model_results_nested_cv" / "predictions_outer.json",
        ROOT / "data" / "real_model_results_nested_cv" / "shuffled_label_nested.json",
        ROOT / "data" / "real_model_results_nested_cv" / "STUDY2_NESTED_CV.md",
        ROOT / "requirements-pipeline.txt",
        AUDIT / "AUDIT_REPORT.md",
        AUDIT / "claims" / "claim_registry.json",
        AUDIT / "claims" / "bibliography_retained.json",
        AUDIT / "provenance" / "LEGACY_STUDY2_RESULTS.md",
        AUDIT / "provenance" / "gdc_access_check.json",
        AUDIT / "manuscript_rebuild" / "cmpb_audited_package" / "README.md",
        AUDIT / "manuscript_rebuild" / "cmpb_audited_package" / "SUBMISSION_CHECKLIST.md",
        AUDIT / "manuscript_rebuild" / "cmpb_audited_package" / "highlights.txt",
    ]
    for src in small:
        if not src.exists():
            print("SKIP missing", src)
            continue
        dst = STAGE / f"{src.parent.name}__{src.name}"
        shutil.copy2(src, dst)
        assets.append(dst)

    # Large matrices (copy into staging for upload)
    large = [
        ROOT / "data" / "real_model_results" / "expression_features_wide.pkl",
        ROOT / "data" / "real_model_results" / "methylation_features_wide.pkl",
        ROOT / "data" / "real_model_results" / "mutation_features.pkl",
        ROOT / "data" / "real_model_results" / "expression_metadata.csv",
    ]
    large_meta = []
    for src in large:
        if not src.exists():
            print("SKIP missing large", src)
            continue
        dst = STAGE / src.name
        print("Copying", src.name, "...")
        shutil.copy2(src, dst)
        digest = sha256_file(dst)
        large_meta.append({
            "name": src.name,
            "bytes": dst.stat().st_size,
            "sha256": digest,
        })
        assets.append(dst)

    sums = [f"{sha256_file(p)}  {p.name}" for p in assets]
    (STAGE / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n")

    notes = f"""# Study 2 audited artifacts ({TAG})

Leakage-free and nested-CV Study 2 outputs for the CMPB rebuild after withdrawal of CMPB-D-26-05600.

## Contents
- Wide expression/methylation matrices and mutation features (derived from GDC open-access TCGA files; see gdc_access_check.json)
- Locked-split leakage-free metrics/predictions
- Nested CV summaries (when present)
- Checksums: SHA256SUMS.txt

## License
- Code: Apache-2.0
- Documentation / eligible derived open-access matrices: CC BY 4.0
- Must acknowledge TCGA/GDC; no re-identification

## Reproduce
```bash
pip install -r requirements-pipeline.txt
python src/pipeline/step4_leakage_free.py
python src/pipeline/step4_nested_cv.py
```

Generated: {datetime.now(timezone.utc).isoformat()}
"""
    (STAGE / "RELEASE_NOTES.md").write_text(notes)
    meta = {
        "tag": TAG,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "assets": [p.name for p in assets] + ["SHA256SUMS.txt", "RELEASE_NOTES.md"],
        "large_matrices": large_meta,
    }
    (STAGE / "release_manifest.json").write_text(json.dumps(meta, indent=2))
    print("Staged", len(assets), "assets in", STAGE)

    if args.publish:
        # Verify GDC recommendation
        gdc = AUDIT / "provenance" / "gdc_access_check.json"
        if gdc.exists():
            rec = json.loads(gdc.read_text()).get("release_recommendation")
            if rec != "publish_derived_matrices":
                raise SystemExit(f"Refusing to publish: GDC check says {rec}")
        cmd = [
            "gh", "release", "create", TAG,
            "--title", "Study 2 audited leakage-free + nested CV artifacts",
            "--notes-file", str(STAGE / "RELEASE_NOTES.md"),
        ]
        if args.draft:
            cmd.append("--draft")
        # Attach all staged files except the directory itself
        for p in sorted(STAGE.iterdir()):
            if p.is_file():
                cmd.append(str(p))
        print("Running:", " ".join(cmd[:8]), f"... ({len(cmd)} args)")
        subprocess.check_call(cmd, cwd=ROOT)
        print("Published", TAG)


if __name__ == "__main__":
    main()
