# Canonical results (official numbers)

> **AUDIT UPDATE (2026-07-30):** CMPB-D-26-05600 withdrawn. Prefer **nested CV** Study 2 numbers below (`step4_nested_cv.py`). Locked-split leakage-free results are continuity evidence. Do **not** cite MLP/TabTransformer Study 2 rows or the legacy 0.7 pp imbalance claim. Do **not** resubmit `science/cmpb_submission/`.

**Use this table for README, talks, GitHub, and reviewer responses.**
Do not cite legacy values (96.5%, 97.6% CUP, 4,913 samples, competitive leaderboard ranks, unreproducible Study 2 deep baselines).

**Venue status:** CMPB-D-26-05600 **withdrawn**. Rebuild package: [`science/audit_2026-07-30/manuscript_rebuild/cmpb_audited_package/`](../science/audit_2026-07-30/manuscript_rebuild/cmpb_audited_package/).
**Not under review at JBI.**

Full audit detail: [science/audit_2026-07-30/AUDIT_REPORT.md](../science/audit_2026-07-30/AUDIT_REPORT.md)

---

## Study 2 — primary estimand (nested CV; prefer)

**Reproduce:** wide features via `step2` / `step2b`, then `python src/pipeline/step4_nested_cv.py`  
**Output:** `data/real_model_results_nested_cv/` and `science/audit_2026-07-30/reruns/study2_nested_cv/`

Protocol: 5 outer folds × 3 repeats; within each outer train, top-2000 gene/probe variance + StandardScaler + model selection are refit inside every inner-training fold (Tier A-strict).

| Item | Value |
|------|-------|
| Samples | 1,248 (156/class; locked balanced IDs) |
| Features per fold | 4,063 (2,000 expr + 2,000 meth + 63 mut) |
| Outer-test BA | **97.38% ± 1.12%** (95% CI 96.82–97.95%) |
| Outer champions | LR 9 / XGBoost 5 / LightGBM 1 (of 15) |
| Feature stability | Gene Jaccard 0.96; probe Jaccard 0.94 |
| Nested shuffled-label | **11.8%** (chance 12.5%) |
| Deep baselines | **Not claimed** |
| Validation | Internal TCGA only |

## Study 2 — locked-split continuity

**Reproduce:** `python src/pipeline/step4_leakage_free.py`  
**Output:** `data/real_model_results_leakage_free/`

| Item | Value |
|------|-------|
| Train / test | 998 / 250 (seed 42) |
| CV champion | XGBoost **98.0%** test BA |
| Other classical (test BA) | LR 98.8%, LightGBM 97.2%, RF 97.2% |
| Shuffled-label control | ~11.6% |

### Legacy artifact (historical; do not prefer)

Original `data/real_model_results/model_results.json` (2026-03-08): LightGBM **98.4%** under global feature selection + test-influenced workflow. Preserved for provenance only.

## Study 1 — out of manuscript scope

Study 1 remains available under `src/pipeline_study1/` for historical reproduction but is **not** part of the rebuilt Study 2 methods manuscript.

| Item | Submitted MS (frozen) | **Reproduced pipeline (2026-06-23)** |
|------|----------------------|--------------------------------------|
| Samples | 158 imbalanced TCGA | 158 |
| LightGBM + SMOTE CV | **95.0% ± 5.4%** | **82.4% ± 2.6%** |
| ICGC external (n=76) | **92.1%** | **25.0%** partial |

## Imbalance robustness (retired as Study 2 evidence)

The legacy 96.4%→95.7% (−0.7 pp) stress test used a different anonymous matrix and is **retired**.

**Replacement:** prevalence-weighted recall on leakage-free champion predictions is **+0.64 pp** vs macro recall.

---

## Do not cite publicly

- **97.6% CUP** — simulated held-out TCGA splits only
- **95.0% / 92.1% Study 1** as current manuscript claims
- **Study 2 MLP 93.6% / TabTransformer 91.6%** — no matching pipeline artifacts
- **Competitive leaderboard** vs FoundationOne
- **Demo Streamlit ~70%** — illustrative sample data
- **Legacy 0.7 pp imbalance drop** — wrong matrix
- **Withdrawn package** `science/cmpb_submission/`
