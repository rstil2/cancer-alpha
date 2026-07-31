# Claim registry

Generated: 2026-07-30T19:51:36.496720+00:00

**Recommended scope:** study2_classical_primary

Suggested title reframe: *Classical models converge on balanced multi-modal TCGA cancer classification under a leakage-aware evaluation*

| ID | Status | Severity | Claim | Action |
|----|--------|----------|-------|--------|
| `S2-classical-convergence` | **qualified** | P0 | Four classical models converge at high held-out balanced accuracy on balanced TCGA Study 2. | Retain as primary result with leakage caveats until step2/2b refactor. |
| `S2-984-lightgbm` | **qualified** | P0 | LightGBM test balanced accuracy 98.4%. | Do not claim 98.4% as leakage-controlled. Prefer audited figure or LR 98.4% with disclosure. |
| `S2-mlp-tabtransformer` | **unsupported** | P0 | MLP 93.6% and TabTransformer 91.6% on Study 2. | Remove from MS, tables, abstract, cover letter, highlights. |
| `S2-design-dominates-architecture` | **unsupported** | P0 | Experimental design dominates model architecture. | Reframe title/thesis to classical-model convergence under balanced multi-modal design. |
| `S2-imbalance-0.7pp` | **removed** | P0 | Imbalance stress test: 96.4% → 95.7% (−0.7 pp). | Retire. Optionally report audited prevalence-weighted recall with limitations. |
| `S2-prevalence-reweight` | **qualified** | P1 | Audited prevalence-weighted recall on Study 2 predictions. | May include as exploratory sensitivity, not as independent natural-cohort validation. |
| `S2-shuffled-control` | **reproduced** | P2 | Shuffled-label negative control near chance. | Include as sanity check. |
| `S1-824` | **qualified** | P0 | Study 1 LightGBM+SMOTE 82.4% ± 2.6% CV. | Retain only as sensitivity with proxy/outcome disclosures; prefer drop-outcome number. |
| `S1-950-921` | **historical** | P0 | Study 1 95.0% ± 5.4% and ICGC 92.1%. | Do not claim as current results. |
| `S1-transformers` | **unsupported** | P0 | Genuine TabTransformer / 58M multimodal transformer in Study 1. | Remove or relabel as exploratory MLP depth proxies. |
| `S1-external-icgc-argo` | **unsupported** | P0 | External validation on ICGC ARGO multi-omics. | Describe as incomplete public transfer check, not ARGO multi-omics validation. |
| `theory-vc-pac` | **unsupported** | P0 | VC/PAC sample-complexity bounds (3,800 / 240,000) and N_e* threshold. | Delete theory section or rewrite as qualitative non-quantitative discussion after review. |
| `stats-paired-tests` | **unsupported** | P0 | Paired t-tests / Bonferroni / bootstrap CIs for deep models. | Remove. |
| `compute-15-60x` | **unsupported** | P1 | MLP/TabTransformer require 15×/60× compute. | Remove. |
| `figures-1-5` | **unsupported** | P0 | Figures 1–5 and graphical abstract support current claims. | Regenerate or delete; do not caption-patch stale images. |
| `shap-study1` | **unsupported** | P1 | Study 1 SHAP BRCA1 0.145 / TP53 0.132 waterfall. | Remove. |
| `learning-curves` | **unsupported** | P1 | LightGBM 93% at n=75; transformers need >200. | Remove. |

---

## Update 2026-07-30 night (leakage-free + nested CV)

Train-only top-2000 gene/probe selection + train-only scaling completed
(`step4_leakage_free.py`). Strict nested CV completed (`step4_nested_cv.py`).

| ID | Status | Note |
|----|--------|------|
| `S2-nested-cv` | **primary** | Outer BA **97.38% ± 1.12%** (5×3; Tier A-strict); shuffle 11.8%. |
| `S2-classical-convergence` | **retained** | Locked-split CV champion XGBoost **98.0%**; LR 98.8%, LGBM/RF 97.2%. |
| `S2-984-lightgbm` | **historical** | Do not lead with unreproducible 98.4% LGBM artifact. |
| `S1-in-manuscript` | **removed** | Study 1 omitted from rebuilt MS scope. |
| Residual FS leakage caveat | **resolved** for primary claims | Upstream meth NA/impute on full extract remains a disclosed limitation. |

Citations: `claims/bibliography_retained.json` (live-verified DOIs + ESL ISBN + LightGBM NeurIPS URL).

