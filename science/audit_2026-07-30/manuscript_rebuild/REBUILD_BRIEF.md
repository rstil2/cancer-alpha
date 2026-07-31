# Manuscript rebuild brief (post-audit)

**Status:** Do **not** resubmit the frozen CMPB package. Rebuild from audited outputs.  
**MS ID (withdrawn):** CMPB-D-26-05600  
**Evidence root:** `science/audit_2026-07-30/`

## Decision gate (locked by claim registry)

| Include? | Item |
|----------|------|
| **Yes — primary** | Study 2 four classical models; train-only scaling; CV champion selection; held-out predictions |
| **Optional — sensitivity** | Study 1 reproduced cohort with outcome clinical features dropped; proxy modalities labelled |
| **No** | MLP / TabTransformer Study 2 rows |
| **No** | Legacy imbalance 96.4→95.7 (−0.7 pp) as Study 2 evidence |
| **No** | VC/PAC / N_e* quantitative theory |
| **No** | Paired t-tests / 15–60× compute / Study 1 SHAP waterfall / learning curves at n=75 |
| **No** | Historical 95.0% / 92.1% as current claims |
| **No** | Legacy Figures 1–5 and current graphical abstract |

## Recommended title

> Classical models converge on balanced multi-modal TCGA cancer classification under a leakage-aware evaluation

(Avoid causal “experimental design dominates architecture” until controlled ablations exist.)

## Numbers allowed in next draft

### Study 2 (audited, train-only scaler)

| Model | CV BA | Test BA |
|-------|------:|--------:|
| XGBoost (CV champion) | 0.973 | **0.980** |
| Logistic Regression | 0.970 | **0.984** |
| LightGBM (fixed params) | 0.969 | **0.972** |
| Random Forest | 0.960 | **0.972** |

Source: `reruns/study2/leakage_aware_results.json`

**Disclosures required:**
- Gene/probe top-2000 selection remains global in current feature pickles (unresolved leakage).
- Original artifact LightGBM/LR 98.4% used global scaling and test-set model selection.
- Shuffled-label control ≈ 0.11 (chance 0.125).

### Prevalence (replacement for retired stress test)

- Macro recall = 0.980; prevalence-weighted recall = 0.987 (Δ +0.64 pp) on the **same** predictions.
- Method: no resampling. Not an independent natural-prevalence cohort.

### Study 1 (optional)

| Setting | CV BA |
|---------|------:|
| Drop outcome clinical + SMOTE | **81.9% ± 2.2%** |
| Drop outcome, no SMOTE | 80.1% ± 2.5% |

Disclose: CN-derived fragmentomics proxies; TCGA expression labelled `icgc_*`; original 158 IDs not recovered; ICGC Xena is incomplete transfer (25%), not ARGO multi-omics.

## Rebuild procedure

1. Start a **new** Word document (do not continue patching the JBI-derived DOCX).
2. Pull every table/number from `claims/claim_registry.json` and `reruns/**`.
3. Regenerate figures only from audited JSON (or omit Study 1 figures).
4. Replace graphical abstract with Study 2 classical convergence + disclosures.
5. Bibliography: keep only cited works; attach DOIs after live verification (`claims/citation_verification.json` is a first pass — 18/37 likely Crossref matches).
6. Sync cover letter, highlights (≤85 chars), competing interests, AI disclosure, data availability (commit hash + planned Zenodo).

## Files to generate next (when drafting)

- `science/audit_2026-07-30/manuscript_rebuild/Combined_Manuscript_AUDITED.docx`
- Updated cover letter / highlights / SoS from this brief
- New figure scripts reading `reruns/study2/leakage_aware_results.json`
