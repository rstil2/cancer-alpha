# Phase 2 — epistasis / non-linear battery

Smoke=False | splits=5 | FS probes=200

## A. Tissue prediction — interactions vs additive

### meth × tmb_log (n=3980)

- Additive BA: **88.53% ± 0.25**
- Epistatic BA: **88.14% ± 0.77**
- Δ BA: **-0.39 pp**
- Shuffled epistatic BA: **2.59%**

### meth × purity (n=3840)

- Additive BA: **87.51% ± 1.20**
- Epistatic BA: **87.29% ± 1.39**
- Δ BA: **-0.22 pp**
- Shuffled epistatic BA: **3.42%**

### meth × cnv_mean_abs_segment_mean (n=2245)

- Additive BA: **88.37% ± 3.04**
- Epistatic BA: **88.05% ± 3.29**
- Δ BA: **-0.32 pp**
- Shuffled epistatic BA: **3.25%**

## A2. Non-linear lineage (meth-only LR vs RF)

- LR BA: **88.53%**
- RF BA: **82.35%**
- Δ (RF−LR): **-6.18 pp**
- Shuffled RF BA: **3.30%** (chance 3.03%)

## B. Probe residual soak (in-sample)

- Probes: **500** | patients: **3980**
- Mean residual after L: **54.00%**
- After L+TMB: **53.29%** (Δ -0.709 pp)
- After L+TMB+TMB²: **53.12%** (Δ vs TMB -0.174 pp)
- After RF(type,TMB): **63.25%** (Δ vs TMB +9.960 pp; in-sample upper bound)

> Engineering result. Not Tier A-strict nested CV; RF soak is in-sample.

