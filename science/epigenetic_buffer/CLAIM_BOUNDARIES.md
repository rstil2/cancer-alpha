# E-NT claim boundaries

Updated: 2026-08-08 (Science/Nature computational upgrade).

## Locked prevalence language (allowed)

| Statement | Status | Source |
|-----------|--------|--------|
| **36.4%** of raw Welch consensus TN-DMRs lose call after type+purity residualization | **Locked** | `phase1/tn_dmr_conditioned/` |
| Limma sensitivity buffer **43.7%** on same raw universe | **Locked** | `tn_dmr_conditioned_limma_summary.json` |
| Residual candidates more DepMap-dependent than raw TN-DMR (Δ≈−0.247) and conditioned remainers (Δ≈−0.252) | **Locked** | `phase3/phase3_depmap_summary.json` |
| Type-holdout median Δ≈−0.193 (5/5 p<0.05) | **Locked** | `phase1/type_holdout/` |

## Still hypothesis / forbidden without new estimand

| Statement | Status |
|-----------|--------|
| >90% of cancer-specific methylation changes are neutral buffer (genome-wide / brief target) | **Not supported** by locked DMR-universe π̂ (36.4%) |
| <10% non-neutral loci are functional drivers | **Not claimed** — DepMap enrichment ≠ driver fraction |
| ICGC external multi-omics validation | **Blocked** — local ICGC meth not matched |

## Forever separate estimands

- Nested-CV methylation→type BA ≠ probe-level R² shares
- Engineering residual-decile screen ≠ DMR-universe buffer prevalence

Protocol freeze: [`NEUTRALITY_ESTIMAND.md`](NEUTRALITY_ESTIMAND.md).
