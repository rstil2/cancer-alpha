# Phase 2 — epistasis / non-linear battery

Smoke=True | splits=3 | FS probes=40

## A. Tissue prediction — interactions vs additive

### meth × tmb_log (n=3980)

- Additive BA: **78.05% ± 1.72**
- Epistatic BA: **78.08% ± 2.24**
- Δ BA: **+0.03 pp**
- Shuffled epistatic BA: **2.95%**

### meth × purity (n=3840)

- Additive BA: **77.68% ± 0.94**
- Epistatic BA: **76.91% ± 1.91**
- Δ BA: **-0.76 pp**
- Shuffled epistatic BA: **3.09%**

### meth × cnv_mean_abs_segment_mean (n=2245)

- Additive BA: **75.94% ± 6.24**
- Epistatic BA: **75.43% ± 6.44**
- Δ BA: **-0.51 pp**
- Shuffled epistatic BA: **2.73%**

## A2. Non-linear lineage (meth-only LR vs RF)

- LR BA: **77.40%**
- RF BA: **70.97%**
- Δ (RF−LR): **-6.43 pp**
- Shuffled RF BA: **2.85%** (chance 3.03%)

## B. Probe residual soak (in-sample)

- Probes: **80** | patients: **3980**
- Mean residual after L: **50.73%**
- After L+TMB: **49.95%** (Δ -0.778 pp)
- After L+TMB+TMB²: **49.77%** (Δ vs TMB -0.177 pp)
- After RF(type,TMB): **60.51%** (Δ vs TMB +10.563 pp; in-sample upper bound)

> Engineering result. Not Tier A-strict nested CV; RF soak is in-sample.

