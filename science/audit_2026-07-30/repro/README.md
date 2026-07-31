# Reproducibility notes — audit package

## What an independent reviewer can do today

| Task | Possible from public git alone? |
|------|----------------------------------|
| Read pipelines `src/pipeline/`, `src/pipeline_study1/` | Yes |
| Reproduce Study 2 98.4% from pickles | **No** — `data/` is gitignored |
| Reproduce Study 1 82.4% | **No** — local outputs required |
| Re-run audited leakage-aware Study 2 | Requires local `data/real_model_results/` |
| Verify claim registry / audit report | Yes (this folder is under `science/` — currently mostly gitignored except `jbi_revision`) |

## Author-machine verification

```bash
cd /Users/stillwell/projects/cancer-alpha
python3 -m pip install -r requirements-pipeline.txt
python3 science/audit_2026-07-30/repro/test_integrity.py
python3 science/audit_2026-07-30/rerun_study2_leakage_aware.py
python3 science/audit_2026-07-30/rerun_study1_audited.py
python3 science/audit_2026-07-30/retire_imbalance.py
python3 science/audit_2026-07-30/build_claim_registry.py
```

## Required Zenodo / archive deposit before resubmission

1. `data/real_model_results/{expression,methylation,mutation}_features.pkl`
2. gene/probe name lists + `model_results.json` + `dataset_info.json`
3. Study 2 audited split manifests + predictions from this audit
4. `data/study1_results/{features_110.pkl,labels.csv,canonical_patient_manifest.json,model_results.json}`
5. `science/audit_2026-07-30/provenance/SHA256SUMS.txt`
6. This audit report and claim registry

## Quarantine (do not ship as CMPB companion)

- `reproducibility_package/` (stale 96.5%)
- `manuscripts/zenodo/` (stale 96.5% / 50k)
- `data/tcga/*.npy` (synthetic)
- `experiments/cup_*.py` outputs (banned public 97.6% claim)
- Legacy transformer: `models/oncura_transformer_real_tcga_balanced/` (different dataset)

## Environment

Use [`requirements-pipeline.txt`](../../../requirements-pipeline.txt), **not** root `requirements.txt` (demo-only).
