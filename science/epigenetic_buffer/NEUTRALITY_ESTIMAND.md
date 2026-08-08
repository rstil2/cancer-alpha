# Neutrality estimand (frozen for Science/Nature upgrade)

Status: **frozen specification** (2026-08-08). Prevalence language in Abstract/Results may use **only** endpoints defined here. The engineering residual-decile screen remains a prioritization tool, not a prevalence claim.

Do **not** force the project brief’s >90% / <10% targets. Report measured fractions.

---

## Two stacked claims

1. **Prevalence (Result 1):** Among *unconditioned cancer DMRs*, what fraction lose differential status after field conditioning (lineage ± purity)? That fraction is the **buffer prevalence among reported cancer DMRs**.
2. **Field correction (Result 2):** Genes nominated by E-NT residual candidates are more CRISPR-dependent (DepMap Chronos) than genes nominated by unconditioned TN-DMRs (and vs conditioned-remaining DMRs).

Classification nested-CV BA and probe-level \(R^2\) shares remain **separate estimands** and must never be equated.

---

## Primary prevalence estimand (DMR universe)

| Element | Definition |
|---------|------------|
| **Universe** | Welch consensus TN-DMR probes: \(q<0.05\), \(\|\Delta\bar\beta\|\ge 0.2\), significant in ≥2 types with ≥10 Solid Tissue Normals (`phase1/tn_dmr/`). Limma consensus = sensitivity universe. |
| **Null / conditioning** | Residualize tumor+normal beta (or M-value) matrices on cancer type indicators; primary sensitivity adds ABSOLUTE purity where available for tumors (normals: purity = 1.0 or omit purity column and use type-only). |
| **Re-test** | Same per-type Welch/BH (primary) and limma/eBayes (sensitivity) thresholds as the raw screen. |
| **Remain** | Probe still consensus DMR after conditioning. |
| **Buffer among DMRs** | \(\hat\pi_{\mathrm{buffer}} = 1 - n_{\mathrm{remain}} / n_{\mathrm{raw}}\). |
| **Primary number** | Welch-conditioned \(\hat\pi_{\mathrm{buffer}}\) on the Welch raw universe. |
| **Sensitivity** | Limma-conditioned on limma raw universe; type-only vs type+purity conditioning. |

Artifacts: `phase1/tn_dmr_conditioned/`.

### Interpretation bounds

- This estimand answers: “Of loci that look like cancer DMRs without conditioning, how many are attributable to lineage/purity field structure?”
- It does **not** claim genome-wide neutrality of all methylation variance.
- It does **not** claim that remaining DMRs are drivers.

---

## Secondary residual non-neutrality FDR

| Element | Definition |
|---------|------------|
| **Cohort** | expr∩meth∩mut∩purity (n=3,840) unless noted; 23,558-probe universe. |
| **Null** | Partition-confined predictive residual after \(L+M+T\): fit on train, score test residual \(R^2\) (or \(1-R^2_{\mathrm{full}}\) predictive). |
| **Null distribution** | Permute train type labels (and/or residualize under permuted designs); default ≥5 folds × ≥200 permutations (upgrade from 50). |
| **Call** | Empirical \(p\) that observed residual exceeds null; BH FDR across probes. |
| **Reports** | (i) all probes; (ii) restricted to raw TN-DMR universe. Mean CV residual share as supporting descriptive. |
| **Not replaced** | Top residual decile ∩ lineage-sig (\(q_L<0.1\)) remains the **engineering DepMap candidate list** for continuity with locked Phase 3. |

Artifacts: `phase1/neutrality_fdr/`.

---

## DepMap punchline contrasts (pre-registered)

Primary cohort: DepMap Public 24Q4 `CRISPRGeneEffect` (Chronos; more negative = more dependent).

| Arm | Gene source |
|-----|-------------|
| Residual candidates | Engineering screen (`depmap_prep_purity/`) |
| Raw TN-DMR | `tn_dmr/tn_dmr_gene_symbols.txt` (exclude residual overlap for control construction as implemented) |
| Conditioned-remaining DMR | Genes from conditioned consensus remainers |
| Residual ∩ remaining | Intersection of residual-candidate and conditioned-remaining gene sets |
| Lineage controls / genome background | Existing Phase 3 definitions |

**Primary punchline tests (one-sided Mann–Whitney, candidates more negative):**

1. Residual candidates vs raw TN-DMR controls  
2. Residual candidates vs conditioned-remaining DMR controls  

---

## Generalization (no ICGC multi-omics)

1. **Type-holdout:** Nominate residual genes on held-in cancer types only; repeat DepMap contrast; optionally score held-out-type DMR concordance.
2. **Public non-TCGA meth BA transfer (optional):** One public HM450/EPIC cohort for methylation→tissue BA only. If unavailable, document and proceed with type-holdout alone. **Do not** claim ICGC matched meth∩mut.

---

## Language rules

| Allowed after lock | Forbidden without lock |
|--------------------|------------------------|
| “X% of unconditioned consensus cancer DMRs lose significance after type/purity conditioning” | “>90% of cancer methylation is neutral” unless \(\hat\pi_{\mathrm{buffer}}\) supports it |
| “Residual-candidate genes are more DepMap-dependent than raw DMR genes” | Equating nested-CV BA with variance explained |
| Measured \(\hat\pi_{\mathrm{buffer}}\) and FDR tallies | ICGC external multi-omics validation |

Update [`CLAIM_BOUNDARIES.md`](CLAIM_BOUNDARIES.md) when prevalence and punchline numbers are locked in STATUS.
