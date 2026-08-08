# E-NT / Epigenetic Buffer — project status

Updated: 2026-08-08 (Science/Nature computational upgrade complete)

## Venue gate (locked decision)

| Criterion | Result |
|-----------|--------|
| DMR-universe buffer prevalence | **36.4%** Welch (limma **43.7%**) — substantial, **not** brief >90% |
| DepMap punchline (residual vs raw / conditioned DMR) | **Holds** (Δ≈−0.25; p≪10⁻¹⁰⁰) |
| Type-holdout generalization | **Holds** (median Δ=−0.193; 5/5) |
| Public non-TCGA meth BA | Deferred (documented) |

**Decision: Gate B — primary target *Genome Biology* (Method article).**  
Packaging: [`FOR_GENOME_BIOLOGY/`](FOR_GENOME_BIOLOGY/). Do **not** force Science/Nature on the current prevalence magnitude.

## Immediate next (submission)

1. Upload to Genome Biology with cover letter + figures + APC-waiver request  
2. Confirm release tag `v2026.08.08-ent-gb` is public  
3. Optional later: external meth BA / wet-lab (not required for first shot)

## Thesis (stacked claims)

1. A substantial fraction of consensus cancer DMRs lose status after type+purity conditioning (buffer among DMRs).  
2. E-NT residual candidates enrich for CRISPR dependency vs raw and conditioned DMR gene sets.

## Locked engineering results

### Prevalence (DMR universe)

- Raw Welch consensus: **4,211** probes  
- Remain after type+purity: **2,679** → **π̂_buffer = 36.4%**  
- Limma sensitivity: **43.7%** buffer  
- Artifacts: `phase1/tn_dmr_conditioned/`

### Variance / CV residual

- Exploratory shares (mut+purity): L 27.9% / M 0.4% / T 0.6% / ε 71.0%  
- CV mean residual: **72.2%** (all probes); **57.9%** (TN-DMR universe)  
- Artifacts: `phase1/neutrality_fdr/`

### Lineage ceilings (unchanged)

| Cohort | Outer BA |
|--------|----------|
| PanCan33 n=8,710 | 92.78% |
| Study2 bal / all | 97.65% / 97.79% |

### DepMap punchline (24Q4)

| Contrast | Δ | p |
|----------|--:|--:|
| Residual vs raw TN-DMR | −0.247 | 5.2×10⁻¹²² |
| Residual vs conditioned remain | −0.252 | 1.1×10⁻¹¹⁷ |
| Type-holdout median | −0.193 | 5/5 <0.05 |

### Cis / window / Phase 2

- Cis-gene 0.039%; window ±50 kb 0.042%; TMB 0.294%  
- Interactions/RF do not beat additive/linear baselines  

## Manuscript

- Spec: [`NEUTRALITY_ESTIMAND.md`](NEUTRALITY_ESTIMAND.md)  
- Manuscript (single file): [`COMBINED_MANUSCRIPT.md`](COMBINED_MANUSCRIPT.md) / [`.docx`](COMBINED_MANUSCRIPT.docx)  
- DOCX export only: `bash science/epigenetic_buffer/build_combined_manuscript.sh`  
- Claims: [`CLAIM_BOUNDARIES.md`](CLAIM_BOUNDARIES.md)  
- GB package: [`FOR_GENOME_BIOLOGY/`](FOR_GENOME_BIOLOGY/)  
- Code release: `v2026.08.08-ent-gb`

