#!/usr/bin/env python3
"""Retire legacy imbalance stress test; document replacement analysis.

Writes science/audit_2026-07-30/reruns/imbalance/.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUDIT = Path(__file__).resolve().parent
OUT = AUDIT / "reruns" / "imbalance"
S2 = AUDIT / "reruns" / "study2" / "leakage_aware_results.json"
LEGACY = ROOT / "science" / "jbi_revision" / "supplementary" / "imbalance_stress_test_results.json"
META = ROOT / "data" / "real_tcga_large" / "dataset_metadata.json"
S2_INFO = ROOT / "data" / "real_model_results" / "dataset_info.json"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    legacy = json.loads(LEGACY.read_text()) if LEGACY.exists() else {}
    s2 = json.loads(S2.read_text()) if S2.exists() else {}
    meta = json.loads(META.read_text()) if META.exists() else {}
    info = json.loads(S2_INFO.read_text()) if S2_INFO.exists() else {}

    retirement = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "RETIRED_AS_STUDY2_EVIDENCE",
        "legacy_claim": {
            "balanced_ba": legacy.get("balanced", {}).get("balanced_accuracy"),
            "imbalanced_ba": legacy.get("imbalanced", {}).get("balanced_accuracy"),
            "source_script": "experiments/imbalance_stress_test.py",
            "source_matrix": "data/real_tcga_large/real_tcga_features_cleaned.csv",
            "matrix_shape": {
                "n_samples": meta.get("total_samples"),
                "n_features": meta.get("total_features"),
            },
        },
        "why_invalid_for_study2": [
            "Uses 1,200×2,000 anonymous feature matrix, not Study 2's 1,248×4,063 patient-linked features.",
            "Natural-prevalence test is resampled from the balanced holdout with replacement for common classes.",
            "np.random.choice is unseeded → non-reproducible.",
            "Hard-coded prevalence approximations, not derived from a documented target population.",
            "Balanced accuracy is largely prevalence-invariant; resampling changes case composition rather than testing prevalence shift cleanly.",
        ],
        "study2_canonical_shape": {
            "n_samples": info.get("total_samples"),
            "n_features": info.get("n_features"),
        },
        "replacement": s2.get("prevalence_reweight"),
        "replacement_method": (
            "Prevalence-weighted recall on audited Study 2 held-out predictions "
            "without duplicating or discarding patients."
        ),
        "manuscript_guidance": [
            "Do not cite 96.4% → 95.7% (−0.7 pp) as Study 2 robustness evidence.",
            "If a prevalence analysis is retained, use the audited prevalence-weighted recall and state limitations.",
            "Prefer a future independent natural-prevalence cohort for a stronger claim.",
        ],
    }
    (OUT / "imbalance_retirement.json").write_text(json.dumps(retirement, indent=2))

    md = [
        "# Imbalance analysis — retirement notice",
        "",
        "## Retired claim",
        "Legacy stress test reported balanced accuracy **96.4% → 95.7% (−0.7 pp)**.",
        "That experiment is **not** Study 2 evidence.",
        "",
        "## Why",
    ]
    for w in retirement["why_invalid_for_study2"]:
        md.append(f"- {w}")
    md += [
        "",
        "## Replacement (audited Study 2 predictions)",
    ]
    pr = retirement.get("replacement") or {}
    if pr:
        md += [
            f"- Balanced accuracy (macro recall): **{pr.get('balanced_accuracy'):.4f}**",
            f"- Prevalence-weighted recall: **{pr.get('prevalence_weighted_recall'):.4f}**",
            f"- Δ: **{pr.get('delta_pp')} pp**",
            f"- Method: {pr.get('method')}",
            "",
            pr.get("note", ""),
        ]
    else:
        md.append("- Study 2 audited results not found; run rerun_study2_leakage_aware.py first.")
    md.append("")
    (OUT / "IMBALANCE_RETIREMENT.md").write_text("\n".join(md))
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
