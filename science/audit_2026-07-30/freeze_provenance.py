#!/usr/bin/env python3
"""Freeze withdrawn CMPB submission artifacts and build provenance manifests.

Writes under science/audit_2026-07-30/ without modifying canonical pipeline outputs.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[2]
AUDIT = Path(__file__).resolve().parent
FREEZE = AUDIT / "freeze"
PROV = AUDIT / "provenance"
MANIFEST_DIR = PROV / "manifests"

RANDOM_STATE = 42
SAMPLES_PER_CLASS = 156
TEST_SIZE = 0.2


def sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_if_exists(src: Path, dst: Path) -> dict:
    dst.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "source": str(src.relative_to(ROOT)) if src.exists() and ROOT in src.parents else str(src),
        "exists": src.exists(),
        "copied": False,
        "sha256": None,
        "bytes": None,
        "mtime": None,
    }
    if not src.exists():
        return meta
    if src.is_file():
        shutil.copy2(src, dst)
        meta["copied"] = True
        meta["sha256"] = sha256_file(dst)
        meta["bytes"] = dst.stat().st_size
        meta["mtime"] = datetime.fromtimestamp(src.stat().st_mtime, tz=timezone.utc).isoformat()
    return meta


def freeze_submission_package() -> dict:
    pkg = ROOT / "science" / "cmpb_submission"
    out = FREEZE / "cmpb_submission_snapshot"
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for p in sorted(pkg.iterdir()):
        if p.is_file():
            files[p.name] = copy_if_exists(p, out / p.name)
    return {
        "manuscript_id": "CMPB-D-26-05600",
        "submission_date": "2026-07-25",
        "status": "withdrawn_requested",
        "note": (
            "Local package snapshot. Exact Editorial Manager binary may differ; "
            "download portal PDF/source if still available and add under freeze/em_receipt/."
        ),
        "files": files,
    }


def checksum_tree(paths: list[Path]) -> dict:
    out = {}
    for p in paths:
        if p.is_file():
            out[str(p.relative_to(ROOT))] = {
                "sha256": sha256_file(p),
                "bytes": p.stat().st_size,
                "mtime": datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).isoformat(),
            }
        elif p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and f.suffix.lower() not in {".pkl"} or (
                    f.is_file() and f.stat().st_size < 50_000_000
                ):
                    # Hash all files under 50MB; large pickles included but may be slow
                    pass
            for f in sorted(p.iterdir()):
                if f.is_file():
                    out[str(f.relative_to(ROOT))] = {
                        "sha256": sha256_file(f),
                        "bytes": f.stat().st_size,
                        "mtime": datetime.fromtimestamp(f.stat().st_mtime, tz=timezone.utc).isoformat(),
                    }
    return out


def reconstruct_study2_splits() -> dict:
    """Replay Study 2 balance+split with seed 42 and emit ID manifests."""
    out_dir = MANIFEST_DIR / "study2"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = ROOT / "data" / "real_model_results"
    expr = pd.read_pickle(res / "expression_features.pkl")
    mut = pd.read_pickle(res / "mutation_features.pkl")
    meth = pd.read_pickle(res / "methylation_features.pkl")
    meta = pd.read_csv(res / "expression_metadata.csv")
    patient_cancer = dict(zip(meta["patient_id"].astype(str), meta["cancer_type"].astype(str)))

    common = set(expr.index.astype(str)) & set(mut.index.astype(str)) & set(meth.index.astype(str))
    common = sorted(common)
    labels = pd.Series({p: patient_cancer[p] for p in common if p in patient_cancer})
    labels = labels[labels.notna()]

    # Balance: min class size capped at SAMPLES_PER_CLASS, matching step4 logic
    class_counts = labels.value_counts()
    n_per = int(min(SAMPLES_PER_CLASS, class_counts.min()))
    balanced_ids = []
    for ct, group in labels.groupby(labels):
        take = group.sample(n=n_per, random_state=RANDOM_STATE).index.tolist()
        balanced_ids.extend(take)
    balanced_ids = sorted(balanced_ids)
    y = labels.loc[balanced_ids]
    le = LabelEncoder()
    y_enc = le.fit_transform(y.values)
    train_ids, test_ids = train_test_split(
        balanced_ids,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_enc,
    )

    payload = {
        "pipeline": "src/pipeline/step4_train_evaluate.py (replayed)",
        "random_state": RANDOM_STATE,
        "samples_per_class_target": SAMPLES_PER_CLASS,
        "samples_per_class_used": n_per,
        "n_common_multimodal": len(common),
        "n_balanced": len(balanced_ids),
        "n_train": len(train_ids),
        "n_test": len(test_ids),
        "n_features": int(expr.shape[1] + mut.shape[1] + meth.shape[1]),
        "classes": list(le.classes_),
        "class_counts_balanced": y.value_counts().to_dict(),
        "warnings": [
            "This reconstructs IDs using current matrices + seed 42.",
            "Original run did not save split manifests; membership is best-effort replay.",
            "Feature selection and scaling in original run used full cohort (leakage).",
        ],
    }
    (out_dir / "balanced_patient_ids.json").write_text(
        json.dumps({"patient_ids": balanced_ids, **{k: payload[k] for k in ("n_balanced", "class_counts_balanced", "classes")}}, indent=2)
    )
    (out_dir / "train_patient_ids.json").write_text(json.dumps({"patient_ids": list(train_ids)}, indent=2))
    (out_dir / "test_patient_ids.json").write_text(json.dumps({"patient_ids": list(test_ids)}, indent=2))
    (out_dir / "split_replay_meta.json").write_text(json.dumps(payload, indent=2))
    return payload


def classify_artifacts() -> dict:
    return {
        "authentic_tcga_processed": [
            "data/real_model_results/expression_features.pkl",
            "data/real_model_results/methylation_features.pkl",
            "data/real_model_results/mutation_features.pkl",
            "data/production_tcga/",
        ],
        "reproduced_study1_pinned": [
            "data/study1_results/canonical_patient_manifest.json",
            "data/study1_results/features_110.pkl",
            "data/study1_results/model_results.json",
        ],
        "proxy_or_imputed": [
            "Study1 fragmentomics (CN-derived proxies)",
            "Study1 icgc_* expression (TCGA genes labeled ICGC)",
            "Study1 clinical median imputation",
            "ICGC Xena external: mutation-only + imputed methylation",
        ],
        "synthetic_or_demo": [
            "data/tcga/*.npy",
            "cancer_genomics_ai_demo_minimal/",
            "demo/",
        ],
        "legacy_unrelated_to_study2": [
            "data/real_tcga_large/ (1200x2000 anonymous; imbalance test input)",
            "archive/legacy_root/scripts/train_transformer_real_tcga_balanced.py",
            "models/oncura_transformer_real_tcga_balanced/",
        ],
        "unreconstructible": [
            "Original Study1 158-patient barcode list used for historical 95.0%/92.1%",
            "Study2 MLP 93.6% / TabTransformer 91.6% result artifacts",
        ],
        "documentation_only_claims": [
            "docs/CANONICAL.md deep baselines MLP/TabTransformer",
            "VC/PAC arithmetic and N_e* phase-transition claims",
            "Learning curves, bias-variance bootstrap, paired t-tests in MS",
        ],
    }


def study1_overlap(study2_common: set[str]) -> dict:
    man = ROOT / "data" / "study1_results" / "canonical_patient_manifest.json"
    if not man.exists():
        return {"error": "missing study1 manifest"}
    s1 = set(json.loads(man.read_text())["patient_ids"])
    return {
        "n_study1": len(s1),
        "n_study2_common_pool": len(study2_common),
        "overlap": len(s1 & study2_common),
        "study1_only": len(s1 - study2_common),
        "note": "Overlapping patients do not make studies independent cohorts.",
    }


def main() -> None:
    FREEZE.mkdir(parents=True, exist_ok=True)
    PROV.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    print("Freezing CMPB package snapshot...")
    pkg = freeze_submission_package()
    (FREEZE / "submission_freeze.json").write_text(json.dumps(pkg, indent=2))

    print("Checksumming key artifacts...")
    checksums = checksum_tree(
        [
            ROOT / "science" / "cmpb_submission",
            ROOT / "data" / "real_model_results",
            ROOT / "data" / "study1_results",
            ROOT / "data" / "real_tcga_large",
            ROOT / "science" / "jbi_revision" / "supplementary" / "imbalance_stress_test_results.json",
            ROOT / "docs" / "CANONICAL.md",
            ROOT / "experiments" / "imbalance_stress_test.py",
        ]
    )
    (PROV / "artifact_checksums.json").write_text(json.dumps(checksums, indent=2))
    lines = ["# SHA256SUMS (audit freeze 2026-07-30)", ""]
    for path, meta in sorted(checksums.items()):
        if meta.get("sha256"):
            lines.append(f"{meta['sha256']}  {path}")
    (PROV / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")

    print("Replaying Study 2 splits...")
    split = reconstruct_study2_splits()
    res = ROOT / "data" / "real_model_results"
    expr = pd.read_pickle(res / "expression_features.pkl")
    mut = pd.read_pickle(res / "mutation_features.pkl")
    meth = pd.read_pickle(res / "methylation_features.pkl")
    common = set(expr.index.astype(str)) & set(mut.index.astype(str)) & set(meth.index.astype(str))
    overlap = study1_overlap(common)

    classification = classify_artifacts()
    provenance = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "manuscript_id": "CMPB-D-26-05600",
        "audit_stance": (
            "Current 98.4%, 82.4%, and 0.7 pp claims are provisional until "
            "leakage-free reruns complete."
        ),
        "study2_split_replay": split,
        "study1_study2_overlap": overlap,
        "artifact_classes": classification,
        "critical_findings_seed": [
            "Study2 feature selection/imputation/scaling fitted on full cohort before split",
            "Study2 best model selected on test set",
            "Study1 original 158 IDs unreconstructible; reproduced cohort pinned",
            "Study1 fragmentomics/ICGC features are proxies; clinical includes outcome fields",
            "Imbalance stress test uses 1200x2000 anonymous matrix, not Study2 1248x4063",
            "MLP/TabTransformer Study2 rows have no matching pipeline artifacts",
        ],
    }
    (PROV / "provenance_manifest.json").write_text(json.dumps(provenance, indent=2))

    # Human-readable summary
    md = [
        "# Provenance freeze — 2026-07-30",
        "",
        f"Manuscript: **CMPB-D-26-05600** (withdrawn requested).",
        "",
        "## Snapshot",
        f"- CMPB package copied to `{FREEZE / 'cmpb_submission_snapshot'}`",
        f"- Checksums: `{PROV / 'SHA256SUMS.txt'}`",
        f"- Study2 ID manifests: `{MANIFEST_DIR / 'study2'}`",
        "",
        "## Study 2 split replay",
        f"- Balanced n={split['n_balanced']} ({split['samples_per_class_used']}/class)",
        f"- Train/test = {split['n_train']}/{split['n_test']}",
        f"- Features = {split['n_features']}",
        "",
        "## Study 1 ∩ Study 2 pool",
        f"- Overlap = {overlap['overlap']} / {overlap['n_study1']} Study1 patients",
        "",
        "## Stance",
        provenance["audit_stance"],
        "",
    ]
    (PROV / "PROVENANCE.md").write_text("\n".join(md))
    print("Done.")
    print(json.dumps({"split": {k: split[k] for k in ("n_balanced", "n_train", "n_test", "n_features")}, "overlap": overlap}, indent=2))


if __name__ == "__main__":
    main()
