# Data access and reproduction

`data/` is **gitignored** (TCGA files are large and restricted). A fresh clone does not include processed feature matrices by default.

---

## Study 2 — recommended path

### Option A: Regenerate from GDC (full reproduction)

1. Download TCGA data via [GDC Data Portal](https://portal.gdc.cancer.gov/) (RNA-seq, methylation, mutations for BRCA, LUAD, COAD, PRAD, STAD, HNSC, LUSC, LIHC).
2. Run the canonical pipeline:

```bash
pip install -r requirements-pipeline.txt
python src/pipeline/step1_file_mapping.py
python src/pipeline/step2_expression_features.py
python src/pipeline/step2b_methylation_features.py
python src/pipeline/step3_mutation_features.py
python src/pipeline/step4_nested_cv.py
python src/pipeline/step4_leakage_free.py   # optional locked-split continuity
```

3. Verify nested: `data/real_model_results_nested_cv/nested_cv_summary.json` → outer BA ≈ **0.974 ± 0.011**.
4. Verify locked split: `data/real_model_results_leakage_free/model_results.json` → CV champion XGBoost ≈ **0.980**.

The older `data/real_model_results/model_results.json` is retained for provenance
only. It records the superseded global-feature-selection workflow and must not be
used for current scientific claims.

### Option B: Use local processed outputs (developer machine)

| File | Purpose |
|------|---------|
| `data/real_model_results/expression_features_wide.pkl` | Wide expression matrix |
| `data/real_model_results/methylation_features_wide.pkl` | Wide methylation matrix |
| `data/real_model_results/mutation_features.pkl` | Mutation features |
| `data/real_model_results_nested_cv/` | Primary nested-CV metrics |
| `data/real_model_results_leakage_free/` | Locked-split continuity metrics |
| `data/real_model_results/model_results.json` | Historical provenance only |
| `data/file_patient_mapping.csv` | GDC file → patient map |

### Option C: GitHub Release

Processed feature matrices and audited predictions are published as GitHub Release
assets:

https://github.com/rstil2/cancer-alpha/releases/tag/v2026.07.30-study2-audit

Files >100 MB cannot live in git history. GDC sampling confirmed open access for
queried Primary Tumor source UUIDs
(`science/audit_2026-07-30/provenance/gdc_access_check.json`). Acknowledge TCGA/GDC
and do not attempt re-identification.

---

## Study 1 — minimal data

Processed Study 1-style features (when present locally):

| Path | Notes |
|------|-------|
| `data/production_tcga/` | Early real TCGA processing |
| `data/raw_tcga/` | Raw downloads |
| Demo package models | 158-sample LR/RF in `demo/models/` |

See [src/pipeline_study1/README.md](../src/pipeline_study1/README.md).

---

## Imbalance stress test

Uses `data/real_tcga_large/real_tcga_features_cleaned.csv` (1,200 balanced samples, 2,000 features) when available locally:

```bash
python experiments/imbalance_stress_test.py
```

---

## What is not manuscript data

| Path | Status |
|------|--------|
| `demo/streamlit_app.py` | Streamlit workflow demo (sample data in UI) |
| `data/processed_50k/`, `data/advanced_multi_omics/` | Archive experiments |
| `archive/experiments/` | Legacy scripts |

---

## Contact

For processed data sharing before Zenodo release: **craig.stillwell@gmail.com**
