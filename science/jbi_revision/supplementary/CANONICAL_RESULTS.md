# Canonical Results — Single Source of Truth

Use these numbers in **GitHub, CMPB submission drafts, and public docs**.  
**Do not cite legacy README values (4,913 samples, 96.5%, 97.6%) unless marked historical.**

| Artifact | Role |
|----------|------|
| `science/cmpb_submission/Combined_Manuscript_CMPB.docx` | **Current first-submission manuscript** (CMPB, $0 subscription) |
| `jbi_revision/submitted_snapshot/` | Historical baseline draft only (not submitted to JBI) |
| `jbi_revision/working/Combined_Manuscript_JBI_REVISED.docx` | Prior JBI-targeted working copy (superseded for submit) |
| This file + `docs/CANONICAL.md` | Numbers that must match `src/pipeline/` / `src/pipeline_study1/` |

**Venue (locked):** *Computer Methods and Programs in Biomedicine* — Elsevier hybrid, choose **subscription** at acceptance (**$0 APC**). Do not select Gold OA unless funding appears.

---

## Study 2 (large balanced) — PRIMARY RESULT (canonical pipeline)

**Verified:** `data/real_model_results/model_results.json` (2026-03-08)

**Pipeline:** `src/pipeline/step1_file_mapping.py` → `step2_expression_features.py` → `step2b_methylation_features.py` → `step3_mutation_features.py` → `step4_train_evaluate.py`

| Parameter | Value |
|-----------|-------|
| Total samples | 1,248 |
| Samples per class (full cohort) | 156 |
| Train / test split | 998 / 250 (80/20, stratified) |
| Features | 4,063 (2,000 expression + 2,000 methylation + 63 mutation) |
| Cancer types | BRCA, COAD, HNSC, LIHC, LUAD, LUSC, PRAD, STAD |
| Validation | Stratified 5-fold CV on training set + held-out test |
| Champion model | LightGBM (Bayesian tuning via Optuna, 20 trials) |
| Random seed | 42 |

### Study 2 — test set balanced accuracy (held-out n=250)

| Model | CV mean ± std | Test balanced accuracy |
|-------|---------------|------------------------|
| LightGBM | 97.8% ± 0.5% | **98.4%** |
| Logistic Regression | 97.0% ± 1.0% | **98.4%** |
| XGBoost | 96.8% ± 0.7% | 98.0% |
| Random Forest | 96.0% ± 0.3% | 97.2% |

### Study 2 — imbalance stress test (canonical for §3.8)

| Test set | Balanced accuracy | Macro-F1 | Weighted-F1 |
|----------|-------------------|----------|-------------|
| Balanced | 96.4% | 96.3% | 96.3% |
| Natural TCGA prevalence | 95.7% | 89.8% | 93.9% |
| Δ | −0.7 pp | −6.5 pp | −2.4 pp |

Source: `experiments/results/imbalance_stress_test_results.json` (2026-06-22). Do **not** cite the superseded Dec-2025 97.5% claim.

---

## Study 1 (small-n) — SENSITIVITY ONLY (reproduced pipeline)

**CMPB manuscript uses Section B only.** Section A is historical and must not appear as a current claim.

### A. Historical baseline draft (2026-06-21) — DO NOT USE IN CMPB MS

| Parameter | Value |
|-----------|-------|
| Balanced accuracy | 95.0% ± 5.4% |
| External ICGC ARGO | 92.1% ± 6.8% |
| Complexity–accuracy R² | 0.78 |

### B. Reproduced pipeline (2026-06-23) — USE THESE

**Pipeline:** `src/pipeline_study1/run_all.py`  
**Outputs:** `data/study1_results/model_results.json`, `external_validation_results.json`

| Parameter | Value |
|-----------|-------|
| Samples | 158 |
| Features | 110 |
| LightGBM + SMOTE CV | **82.4% ± 2.6%** (10 runs × 5-fold) |
| TCGA held-out external | **83.7%** balanced accuracy (n=68) |
| ICGC Xena partial | **25.0%** — incomplete modalities; **not a primary claim** |
| Complexity–accuracy R² (reproduced) | ~0.03 — **do not claim R²=0.78** |

---

## Deep learning baselines (Study 2, manuscript)

| Model | Test balanced accuracy | vs LightGBM |
|-------|------------------------|-------------|
| MLP (6-layer) | 93.6% | −4.8 pp |
| TabTransformer | 91.6% | −6.8 pp |

---

## Numbers that must NOT appear in CMPB text (unless marked historical)

| Wrong / stale | Use instead |
|---------------|-------------|
| 4,913 samples | 1,248 (Study 2) or 158 (Study 1) |
| 96.5% / 97.6% / 95.33% | 98.4% (Study 2 test) |
| 95.0% Study 1 | **82.4% ± 2.6%** CV |
| 92.1% ICGC as current claim | Mention only as retired estimate; use **83.7%** TCGA held-out |
| R² = 0.78 (Study 1) | Do not claim; Study 2 carries architecture comparison |
| 97.5% imbalance test | **95.7%** (2026-06-22 re-run) |
| Exp 2 feature-shuffle / pathway negative control | **Do not include** (inconclusive; not an earlier Exp 1) |
| Historical Study 1 12-model table (95.0% ± 5.4%, …) | Table 1 = reproduced LightGBM CV + held-out checks only |
| Transformer as champion | LightGBM (or LR tied at 98.4%) |

---

## Repository map

| Purpose | Path |
|---------|------|
| **Study 2 reproduction** | `src/pipeline/` |
| **Study 1 reproduction** | `src/pipeline_study1/` |
| Imbalance robustness | `experiments/imbalance_stress_test.py` |
| **CMPB upload package** | `science/cmpb_submission/` |
