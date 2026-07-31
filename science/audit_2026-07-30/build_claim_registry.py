#!/usr/bin/env python3
"""Build machine-readable claim registry from audited evidence."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

AUDIT = Path(__file__).resolve().parent
OUT = AUDIT / "claims"
S2 = AUDIT / "reruns" / "study2" / "leakage_aware_results.json"
S1 = AUDIT / "reruns" / "study1" / "study1_audited_results.json"
IMB = AUDIT / "reruns" / "imbalance" / "imbalance_retirement.json"


def claim(cid, text, status, evidence, action, severity="P1"):
    return {
        "id": cid,
        "claim": text,
        "status": status,  # reproduced | qualified | historical | unsupported | removed
        "severity": severity,
        "evidence": evidence,
        "action": action,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s2 = json.loads(S2.read_text()) if S2.exists() else {}
    s1 = json.loads(S1.read_text()) if S1.exists() else {}
    imb = json.loads(IMB.read_text()) if IMB.exists() else {}

    s2c = s2.get("comparison_to_original_artifact", {})
    s1a = s1.get("audited", {})

    claims = [
        claim(
            "S2-classical-convergence",
            "Four classical models converge at high held-out balanced accuracy on balanced TCGA Study 2.",
            "qualified",
            {
                "audited_test_ba": {k: v.get("audited_test_ba") for k, v in s2c.items()},
                "champion_by_cv": s2.get("champion_by_cv"),
                "note": "Train-only scaler; feature selection still global in pickles.",
            },
            "Retain as primary result with leakage caveats until step2/2b refactor.",
            "P0",
        ),
        claim(
            "S2-984-lightgbm",
            "LightGBM test balanced accuracy 98.4%.",
            "qualified",
            {
                "original": s2c.get("LightGBM", {}).get("original_test_ba"),
                "audited_train_scaler_only": s2c.get("LightGBM", {}).get("audited_test_ba"),
                "delta_pp": s2c.get("LightGBM", {}).get("delta_pp"),
            },
            "Do not claim 98.4% as leakage-controlled. Prefer audited figure or LR 98.4% with disclosure.",
            "P0",
        ),
        claim(
            "S2-mlp-tabtransformer",
            "MLP 93.6% and TabTransformer 91.6% on Study 2.",
            "unsupported",
            {"pipeline": "src/pipeline/step4 trains only LGBM/XGB/RF/LR; no matching artifacts"},
            "Remove from MS, tables, abstract, cover letter, highlights.",
            "P0",
        ),
        claim(
            "S2-design-dominates-architecture",
            "Experimental design dominates model architecture.",
            "unsupported",
            {"reason": "No controlled ablation holding architecture fixed while varying design factors; studies differ in panel/features/n/balancing."},
            "Reframe title/thesis to classical-model convergence under balanced multi-modal design.",
            "P0",
        ),
        claim(
            "S2-imbalance-0.7pp",
            "Imbalance stress test: 96.4% → 95.7% (−0.7 pp).",
            "removed",
            imb.get("why_invalid_for_study2", []),
            "Retire. Optionally report audited prevalence-weighted recall with limitations.",
            "P0",
        ),
        claim(
            "S2-prevalence-reweight",
            "Audited prevalence-weighted recall on Study 2 predictions.",
            "qualified",
            s2.get("prevalence_reweight"),
            "May include as exploratory sensitivity, not as independent natural-cohort validation.",
            "P1",
        ),
        claim(
            "S2-shuffled-control",
            "Shuffled-label negative control near chance.",
            "reproduced",
            s2.get("shuffled_label_control"),
            "Include as sanity check.",
            "P2",
        ),
        claim(
            "S1-824",
            "Study 1 LightGBM+SMOTE 82.4% ± 2.6% CV.",
            "qualified",
            {
                "original": s1.get("original_artifact"),
                "audited_full": {
                    "mean": s1a.get("full_110", {}).get("cv_mean_pct"),
                    "std": s1a.get("full_110", {}).get("cv_std_pct"),
                },
                "audited_drop_outcome": {
                    "mean": s1a.get("drop_outcome_clinical", {}).get("cv_mean_pct"),
                    "std": s1a.get("drop_outcome_clinical", {}).get("cv_std_pct"),
                },
            },
            "Retain only as sensitivity with proxy/outcome disclosures; prefer drop-outcome number.",
            "P0",
        ),
        claim(
            "S1-950-921",
            "Study 1 95.0% ± 5.4% and ICGC 92.1%.",
            "historical",
            {"note": "Original 158 IDs unreconstructible; not recovered under public pipeline."},
            "Do not claim as current results.",
            "P0",
        ),
        claim(
            "S1-transformers",
            "Genuine TabTransformer / 58M multimodal transformer in Study 1.",
            "unsupported",
            {"code": "step4b uses MLPClassifier proxies"},
            "Remove or relabel as exploratory MLP depth proxies.",
            "P0",
        ),
        claim(
            "S1-external-icgc-argo",
            "External validation on ICGC ARGO multi-omics.",
            "unsupported",
            {"actual": "legacy Xena hub; mutation-only + imputed methylation; 25% BA"},
            "Describe as incomplete public transfer check, not ARGO multi-omics validation.",
            "P0",
        ),
        claim(
            "theory-vc-pac",
            "VC/PAC sample-complexity bounds (3,800 / 240,000) and N_e* threshold.",
            "unsupported",
            {"reason": "Arithmetic inconsistent by ~1000×; no empirical shattering artifacts."},
            "Delete theory section or rewrite as qualitative non-quantitative discussion after review.",
            "P0",
        ),
        claim(
            "stats-paired-tests",
            "Paired t-tests / Bonferroni / bootstrap CIs for deep models.",
            "unsupported",
            {"reason": "No implementation or output in canonical pipelines."},
            "Remove.",
            "P0",
        ),
        claim(
            "compute-15-60x",
            "MLP/TabTransformer require 15×/60× compute.",
            "unsupported",
            {"reason": "No Study 2 deep timing protocol or artifacts."},
            "Remove.",
            "P1",
        ),
        claim(
            "figures-1-5",
            "Figures 1–5 and graphical abstract support current claims.",
            "unsupported",
            {"reason": "Legacy images show 95%, R²=0.78, transformer curves, etc."},
            "Regenerate or delete; do not caption-patch stale images.",
            "P0",
        ),
        claim(
            "shap-study1",
            "Study 1 SHAP BRCA1 0.145 / TP53 0.132 waterfall.",
            "unsupported",
            {"reason": "No Study 1 SHAP pipeline/output."},
            "Remove.",
            "P1",
        ),
        claim(
            "learning-curves",
            "LightGBM 93% at n=75; transformers need >200.",
            "unsupported",
            {"reason": "No learning-curve artifact for reproduced cohort."},
            "Remove.",
            "P1",
        ),
    ]

    registry = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "manuscript_id": "CMPB-D-26-05600",
        "decision_gate": {
            "recommended_scope": "study2_classical_primary",
            "include_study1": "optional_sensitivity_only",
            "include_deep_models": False,
            "include_legacy_imbalance": False,
            "include_vc_theory": False,
            "title_reframe": (
                "Classical models converge on balanced multi-modal TCGA cancer "
                "classification under a leakage-aware evaluation"
            ),
        },
        "counts": {
            "total": len(claims),
            "reproduced": sum(1 for c in claims if c["status"] == "reproduced"),
            "qualified": sum(1 for c in claims if c["status"] == "qualified"),
            "historical": sum(1 for c in claims if c["status"] == "historical"),
            "unsupported": sum(1 for c in claims if c["status"] == "unsupported"),
            "removed": sum(1 for c in claims if c["status"] == "removed"),
        },
        "claims": claims,
    }
    (OUT / "claim_registry.json").write_text(json.dumps(registry, indent=2))

    # markdown table
    lines = [
        "# Claim registry",
        "",
        f"Generated: {registry['generated_at']}",
        "",
        f"**Recommended scope:** {registry['decision_gate']['recommended_scope']}",
        "",
        f"Suggested title reframe: *{registry['decision_gate']['title_reframe']}*",
        "",
        "| ID | Status | Severity | Claim | Action |",
        "|----|--------|----------|-------|--------|",
    ]
    for c in claims:
        lines.append(
            f"| `{c['id']}` | **{c['status']}** | {c['severity']} | {c['claim']} | {c['action']} |"
        )
    lines.append("")
    (OUT / "CLAIM_REGISTRY.md").write_text("\n".join(lines))
    print(json.dumps(registry["counts"], indent=2))
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
