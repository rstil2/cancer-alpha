# Epigenetic Buffer Hypothesis (E-NT)

Leakage-free Epigenetic Neutrality Test: condition methylation variance on lineage, purity, and somatic load; isolate non-neutral residual; validate on DepMap.

Source brief: [`The Epigenetic Buffer Hypothesis.docx`](../../The%20Epigenetic%20Buffer%20Hypothesis.docx)  
Claim boundaries: [`CLAIM_BOUNDARIES.md`](CLAIM_BOUNDARIES.md)

## Phase status

| Phase | Goal | Status |
|-------|------|--------|
| 1 | Leakage-free baseline + lineage upper bound + E-NT residuals | **Locked engineering** |
| 2 | Epistatic / non-linear nulls | **Locked engineering** (battery) |
| 3 | DepMap CRISPR validation | **Locked engineering** |

**Venue gate:** Gate B — primary target ***Genome Biology*** (Method). Packaging: [`FOR_GENOME_BIOLOGY/`](FOR_GENOME_BIOLOGY/).

**Manuscript (edit this file only):** [`COMBINED_MANUSCRIPT.md`](COMBINED_MANUSCRIPT.md) / [`.docx`](COMBINED_MANUSCRIPT.docx) · Neutrality spec (engineering): [`NEUTRALITY_ESTIMAND.md`](NEUTRALITY_ESTIMAND.md) · Claims: [`CLAIM_BOUNDARIES.md`](CLAIM_BOUNDARIES.md) · Status: [`STATUS.md`](STATUS.md)

Export DOCX from the combined manuscript:

```bash
bash science/epigenetic_buffer/build_combined_manuscript.sh
```

Section `*_DRAFT.md` files are legacy scaffolding and are not maintained.

## Phase 1 commands

Use the `cancer-alpha` conda env (pickles require compatible NumPy):

```bash
PY=/Users/stillwell/miniconda3/envs/cancer-alpha/bin/python

# Inventory current matched cohorts vs pan-cancer raw holdings
$PY src/pipeline_ent/phase1_cohort_inventory.py

# Methylation-only tissue/lineage nested CV (smoke)
$PY src/pipeline_ent/phase1_lineage_baseline.py --smoke --modality meth

# Full protocol (5 outer × 3 repeats; train-only FS + scale)
$PY src/pipeline_ent/phase1_lineage_baseline.py --modality meth
```

Outputs land under `science/epigenetic_buffer/phase1/`.

## Phase 1 results so far (measured)

Methylation → cancer-type lineage upper bound (Tier A-strict nested CV):

| Cohort | Types | n | Outer BA | Shuffled |
|----------|------:|------:|----------|----------|
| Study2 balanced 156×8 | 8 | 1,248 | **97.65% ± 1.19%** | 11.6% (chance 12.5%) |
| Study2 all_matched | 8 | 3,148 | **97.79% ± 0.39%** | 11.9% |
| **PanCan33 all_matched** | **33** | **8,710** | **92.78% ± 1.28%** | **3.0% (chance 3.0%)** |
| PanCan33 balanced 35×33 | 33 | 1,155 | **90.97% ± 1.76%** | 2.9% |

Artifacts: `phase1/lineage_meth_*`, `phase1/pancan33_meth_*`, `phase1/ent_residual_mut/`

### E-NT variance decomposition (expr∩meth∩mut, n=3,980, 23,558 probes)

| Component | Mut only (n=3,980) | Mut+CNV (n=2,245) | Mut+purity (n=3,840) |
|-----------|-------------------:|------------------:|---------------------:|
| Lineage (L) | **28.0%** | **28.3%** | **27.9%** |
| Somatic incremental (M) | **0.4%** | **0.9%** | **0.4%** |
| Purity incremental (T) | — | — | **0.6%** |
| Residual (ε) | **71.6%** | **70.8%** | **71.0%** |

Residual candidates: **2,328** / **2,294** / **2,324** (~9.9%).

Cis-genic nonsyn mut density (n=3,980, all probes): mean incremental R² **0.039%** vs global TMB **0.294%** (`phase1/cis_somatic/`).

This is a **lineage upper bound** / engineering residual screen, not a neutrality-fraction paper claim.

## Next Phase 1–2 engineering

1. ~~Remap / rebuild / lineage / residual (no purity)~~ done
2. ~~ABSOLUTE purity ingest + join~~ done
3. ~~E-NT null with purity term T~~ done
4. ~~Residual probes → genes (DepMap prep)~~ done → `phase1/depmap_prep_purity/` (~3,153 genes)
5. ~~Phase 2 epistasis battery~~ done → `phase2/epistasis_battery/` (interactions ≤0; RF underperforms LR)
6. ~~Phase 3 DepMap CRISPR contrast~~ done → `phase3/` (24Q4 CRISPRGeneEffect)
7. ~~Figures 1A / 1B / 2 / 3~~ done → `figures/`
8. ~~Manuscript section drafts (Abstract→Discussion)~~ done → md+docx under `science/epigenetic_buffer/`

### Phase 3 DepMap directionality (engineering; freeze before paper claims)

DepMap 24Q4 Chronos gene effect (more negative = more dependent):

| Contrast | Candidates mean | Control mean | Δ | one-sided p |
|----------|----------------:|-------------:|--:|------------:|
| vs lineage-dominated controls | **−0.290** | −0.084 | **−0.206** | 9.9×10⁻⁷² |
| vs DMR-proxy (top lineage decile) | **−0.290** | −0.065 | **−0.225** | 5.6×10⁻⁸⁰ |
| vs genome-wide background | **−0.290** | −0.143 | **−0.147** | 3.0×10⁻⁶³ |

Scored 2,402 / 3,153 residual-candidate genes.

Tumor–normal DMR control (Welch/BH, 17 types, consensus ≥2 types): **4,211** probes → **4,278** genes → DepMap Δ **−0.247** (p=5.2×10⁻¹²²) vs residual candidates. See `phase1/tn_dmr/` and `phase3/PHASE3_DEPMAP.md`.

Figures: `fig1a_ent_schematic`, `fig1b_variance_decomposition`, `fig2_nested_cv_integrity`, `fig3_depmap_dependency` under `figures/`.

```bash
PY=/Users/stillwell/miniconda3/envs/cancer-alpha/bin/python
export MPLCONFIGDIR=.mplconfig
$PY src/pipeline_ent/generate_ent_figures.py
```

- Reuses Study 2 Tier A-strict helpers in `src/pipeline/nested_cv_utils.py` (train-only variance FS, train-only scaler).
- Phase 1 lineage estimand uses **cancer type / project_id as tissue proxy** on methylation.
- PanCan33 matched matrices live under `data/ent_pancan33/` (expr∩meth n=8,710).
