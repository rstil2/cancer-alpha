# Full scientific and reproducibility audit report

**Date:** 2026-07-30  
**Manuscript:** CMPB-D-26-05600 (withdrawal requested)  
**Package:** `science/audit_2026-07-30/`

## Executive verdict

**Not ready to resubmit.** The withdrawn manuscript mixes reproducible classical-model results with unsupported deep-learning comparisons, invalid theory arithmetic, stale figures, and an imbalance experiment that is not Study 2. Pipeline integrity checks pass on patient uniqueness and matrix shapes, but **evaluation design has material leakage** (global feature selection; historically global scaling and test-set model selection).

**Defensible next paper:** audited Study 2 classical-model convergence (optional Study 1 sensitivity), without transformers, without the 0.7 pp stress-test claim, without VC/PAC numerics.

## What was done

| Step | Output |
|------|--------|
| Freeze CMPB package + checksums | `freeze/`, `provenance/SHA256SUMS.txt` |
| Replay Study 2 patient splits | `provenance/manifests/study2/` |
| Study 2 integrity + leakage-aware rerun | `reruns/study2/` |
| Study 1 outcome-drop + fold-local impute | `reruns/study1/` |
| Retire imbalance stress test | `reruns/imbalance/` |
| Claim registry + Crossref first pass | `claims/` |
| Repro deps + integrity tests | `requirements-pipeline.txt`, `repro/` |
| Rebuild brief + Word skeleton | `manuscript_rebuild/` |

## Critical findings (P0)

1. **Study 2 feature selection leakage (unresolved):** top-2000 genes/probes chosen on the full cohort in `step2` / `step2b` before any split. Audited rerun fixes scaler fit and champion selection only.
2. **Study 2 deep baselines unsupported:** MLP 93.6% / TabTransformer 91.6% absent from `model_results.json` and `src/pipeline/`.
3. **Imbalance 0.7 pp is not Study 2:** uses anonymous 1,200×2,000 `real_tcga_large`, unseeded with-replacement resampling.
4. **Study 1 “transformers” are MLP proxies** (`step4b`).
5. **Study 1 outcome leakage risk:** clinical features included vital status, days_to_death, follow-up, tumor status, neoplasm.
6. **VC/PAC arithmetic invalid** (~1000× errors); no empirical shattering artifacts.
7. **Figures 1–5 + graphical abstract stale** (95%, R²=0.78, transformer curves).
8. **Public clone cannot reproduce** primary numbers (`data/` gitignored; root `requirements.txt` is demo-only).

## Audited numbers (use these)

### Study 2 — train-only scaler, CV champion, fixed LightGBM params

| Model | Test BA | Δ vs original artifact |
|-------|--------:|-----------------------:|
| Logistic Regression | **0.984** | 0.00 pp |
| XGBoost (CV champion) | **0.980** | 0.00 pp |
| LightGBM | **0.972** | **−1.21 pp** |
| Random Forest | **0.972** | 0.00 pp |

Shuffled-label control: **0.112** (chance 0.125).

Prevalence reweight (same predictions, no resampling): macro recall 0.980 → weighted 0.987 (**+0.64 pp**).

### Study 1 — optional sensitivity

| Setting | CV BA |
|---------|------:|
| Original artifact | 82.4% ± 2.6% |
| Audited full 110 | 81.9% ± 2.3% |
| Drop outcome clinical | **81.9% ± 2.2%** |
| Drop outcome, no SMOTE | 80.1% ± 2.5% |

## Claim registry summary

17 claims scored: 1 reproduced, 4 qualified, 1 historical, 10 unsupported, 1 removed.  
See `claims/CLAIM_REGISTRY.md`.

## Citations

Curated live DOI pass: **27/37** verified (`claims/citation_verification_curated.json`). Books/grey literature without DOI: 5. Needs manual / omit: remaining. Do not use rejected false-positive DOIs from the automated-only pass.

## Resubmission readiness checklist

- [x] Withdraw / do not resubmit frozen CMPB-D-26-05600 package
- [x] Permanent Study 2 step4 fix: train-only scaler + CV champion + split ID manifests
- [x] Study 1 outcome clinical fields excluded by default; MLP proxies no longer mislabelled as transformers
- [x] Audited figures regenerated from JSON only
- [x] Audited manuscript package built (`manuscript_rebuild/cmpb_audited_package/`)
- [x] Release-asset inventory with checksums prepared (originally staged under `zenodo_staging/`; destination changed to GitHub Releases)
- [x] Refactor step2/2b wide matrices + `step4_leakage_free.py` re-run (CV champion XGBoost 98.0%)
- [x] Strict nested CV (`step4_nested_cv.py`): outer BA 97.38% ± 1.12%
- [x] Attach large feature pickles and audited artifacts to GitHub Release `v2026.07.30-study2-audit`
- [x] Bibliography pruned to live-verified DOIs + ISBN + LightGBM NeurIPS URL
- [x] Editorial Manager withdrawal confirmed for CMPB-D-26-05600
- [x] Study 1 removed from rebuilt manuscript scope
- [x] LICENSE corrected to Apache-2.0 (+ CC BY 4.0 docs); lapsed patent disclosed

## How to re-run this audit

```bash
python3 science/audit_2026-07-30/freeze_provenance.py
python3 science/audit_2026-07-30/rerun_study2_leakage_aware.py
python3 science/audit_2026-07-30/rerun_study1_audited.py
python3 science/audit_2026-07-30/retire_imbalance.py
python3 science/audit_2026-07-30/build_claim_registry.py
python3 science/audit_2026-07-30/repro/test_integrity.py
python3 src/pipeline/step4_leakage_free.py
python3 science/audit_2026-07-30/manuscript_rebuild/generate_audited_figures.py
python3 science/audit_2026-07-30/manuscript_rebuild/build_audited_package.py
```
