# Manuscript outline — Epigenetic Buffer Hypothesis / E-NT

Working title (stacked claim):  
**Field-conditioned neutrality testing shows that a substantial fraction of cancer DMRs are buffer, while residual methylation candidates enrich for CRISPR dependency**

Primary venue (Gate B): *Nature Genetics* / *Genome Biology* / *Cell Systems* — not forced Science/Nature (π̂_buffer = 36.4%, not >90%).

Status: **engineering + locked prevalence/punchline** (2026-08-08). Spec: [`NEUTRALITY_ESTIMAND.md`](NEUTRALITY_ESTIMAND.md). **Manuscript (edit only):** [`COMBINED_MANUSCRIPT.md`](COMBINED_MANUSCRIPT.md). Section `*_DRAFT.md` files are legacy and not maintained.

---

## 1. Framing

**Stacked claims:**

1. **Prevalence (DMR universe):** A substantial fraction of consensus tumor–normal DMRs lose status after type+purity residualization (**36.4%** Welch; **43.7%** limma).  
2. **Punchline:** E-NT residual-candidate genes are more DepMap-dependent than raw and conditioned-remaining DMR genes (Δ ≈ −0.25); type-holdout holds.

**Two estimands (keep distinct):** nested-CV BA vs probe-level \(R^2\) / CV residual. Do **not** equate them. Do **not** claim genome-wide >90% neutrality.

---

## 2. Results skeleton (locked numbers only)

Full narrative draft: [`RESULTS_DRAFT.md`](RESULTS_DRAFT.md) / [`RESULTS_DRAFT.docx`](RESULTS_DRAFT.docx).

### 2.1 Lineage upper bounds (Figure 2)

| Cohort | n | Types | Outer BA | Shuffled |
|--------|--:|------:|----------|----------|
| 8-type balanced | 1,248 | 8 | 97.65% ± 1.19% | 11.6% (chance 12.5%) |
| 8-type all-matched | 3,148 | 8 | 97.79% ± 0.39% | 11.9% |
| 33-type all-matched | 8,710 | 33 | 92.78% ± 1.28% | 3.0% (chance 3.0%) |
| 33-type balanced 35×33 | 1,155 | 33 | 90.97% ± 1.76% | 2.9% |

Protocol: Tier A-strict nested CV (train-only top-2000 variance FS + scaler; 5×3). Champion: LogisticRegression on all reported runs.

### 2.2 E-NT variance decomposition (Figure 1B)

Cohort: expr∩meth∩mut (±CNV/purity), 23,558 probes.

| Model | n | L | M | T | ε |
|-------|--:|--:|--:|--:|--:|
| +mut | 3,980 | 28.0% | 0.4% | — | 71.6% |
| +mut+CNV | 2,245 | 28.3% | 0.9% | — | 70.8% |
| +mut+purity | 3,840 | 27.9% | 0.4% | 0.6% | 71.0% |

Residual-candidate screen (top residual decile ∩ lineage-significant): ~2,324 probes → ~3,153 genes (purity model).

**Locked prevalence (DMR universe):** type+purity conditioning → **π̂_buffer = 36.4%** (Welch); limma **43.7%**. Genome-wide >90% **not** claimed.

### 2.3 Epistasis / non-linear nulls (Phase 2)

Tissue prediction battery (200 FS probes, stratified CV; engineering, not Tier A-strict nested):

| Contrast | Δ BA |
|----------|-----:|
| meth×TMB vs additive | −0.39 pp |
| meth×purity vs additive | −0.22 pp |
| meth×CNV vs additive | −0.32 pp |
| RF − LR (meth-only) | −6.18 pp |

Residual soak (in-sample, 500 probes): quadratic TMB adds −0.17 pp residual vs linear TMB; RF does not absorb ε better than linear OLS under these settings.

Artifacts: `phase2/epistasis_battery/`.

### 2.4 DepMap validation (Figure 3) + type-holdout

DepMap 24Q4 CRISPRGeneEffect; more negative = more dependent. Residual-candidate genes (n scored = 2,402):

| Contrast | Δ mean gene effect | one-sided MW p |
|----------|-------------------:|---------------:|
| vs lineage-dominated controls | −0.206 | 9.9×10⁻⁷² |
| vs DMR-proxy (top lineage decile) | −0.225 | 5.6×10⁻⁸⁰ |
| vs **tumor–normal Welch/BH DMRs** | −0.247 | 5.2×10⁻¹²² |
| vs **conditioned-remaining DMRs** | −0.252 | 1.1×10⁻¹¹⁷ |
| vs **tumor–normal limma/eBayes DMRs** | −0.248 | 9.7×10⁻¹²³ |
| vs genome-wide background | −0.147 | 3.0×10⁻⁶³ |

Type-holdout (5×25% types): median Δ=**−0.193**; 5/5 p<0.05.

TN-DMR: Welch/BH 4,211 / limma 4,195 (Jaccard 0.996). Conditioned remain 2,679 probes.

---

## 3. Figure plan

| Figure | Content | Artifact |
|--------|---------|----------|
| 1A | E-NT schematic vs unconditioned DMR selection | `figures/fig1a_*.png` |
| 1B | Variance decomposition stacked bars | `figures/fig1b_*.png` |
| 2A/B | Nested CV BA vs shuffle; fold strip | `figures/fig2_*.png` |
| 3 | DepMap dependency violins (+ conditioned remain) | `figures/fig3_*.png` |
| 4 | Buffer prevalence among raw cancer DMRs | `figures/fig4_*.png` |

---

## 4. Methods blocks

Full working draft: [`METHODS_DRAFT.md`](METHODS_DRAFT.md).

1. TCGA 33-type mapping + feature build (`data/ent_pancan33/`)  
2. Nested CV Tier A-strict lineage ceiling  
3. E-NT OLS null \(Y \sim L + M + T\); partition-confined lineage R² permutations  
4. Residual-candidate definition (document quantile rule)  
5. DepMap 24Q4 Chronos contrast + control definitions  
6. Code/data availability: repo path; ABSOLUTE mastercalls; DepMap Figshare doi:10.25452/figshare.plus.27993248.v1  

---

## 5. Discussion points (keep measured)

Full narrative draft: [`DISCUSSION_DRAFT.md`](DISCUSSION_DRAFT.md) / [`DISCUSSION_DRAFT.docx`](DISCUSSION_DRAFT.docx).

- High tissue predictability from methylation is consistent with strong lineage memory, but probe R² shows large residual variance — reconcile these estimands explicitly.  
- Global TMB/CNV/purity explain little incremental probe variance; cis-gene and ±50 kb window density both fail to beat TMB.  
- Residual candidates enrich for CRISPR dependency vs lineage/DMR controls — functional enrichment, not proof of driver status for every gene.  
- Brief’s >90% neutral / <10% driver language needs a locked neutrality estimand before use in abstract.

---

## 6. Immediate writing / analysis backlog

1. ~~Tumor–normal DMR control~~ done (Welch/BH + limma sensitivity)  
2. ~~Cis-genic somatic density~~ done — weaker than global TMB  
3. ~~Genomic-window cis density~~ done — also weaker than TMB (0.042%)  
4. ~~Phase 2 battery~~ done — interactions/non-linear do not beat additive/linear  
5. ~~Abstract / Intro / Methods / Results / Discussion drafts~~ done (md+docx)  
6. ~~Combined manuscript~~ done — [`COMBINED_MANUSCRIPT.md`](COMBINED_MANUSCRIPT.md) / [`.docx`](COMBINED_MANUSCRIPT.docx)  
7. Optional: DSS if reviewers demand it; author list / GDC freeze / venue packaging

Primary artifact index: [`STATUS.md`](STATUS.md), [`README.md`](README.md).
