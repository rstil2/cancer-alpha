# Imbalance analysis — retirement notice

## Retired claim
Legacy stress test reported balanced accuracy **96.4% → 95.7% (−0.7 pp)**.
That experiment is **not** Study 2 evidence.

## Why
- Uses 1,200×2,000 anonymous feature matrix, not Study 2's 1,248×4,063 patient-linked features.
- Natural-prevalence test is resampled from the balanced holdout with replacement for common classes.
- np.random.choice is unseeded → non-reproducible.
- Hard-coded prevalence approximations, not derived from a documented target population.
- Balanced accuracy is largely prevalence-invariant; resampling changes case composition rather than testing prevalence shift cleanly.

## Replacement (audited Study 2 predictions)
- Balanced accuracy (macro recall): **0.9801**
- Prevalence-weighted recall: **0.9865**
- Δ: **0.64 pp**
- Method: prevalence_weighted_recall_on_same_predictions_no_resampling

This does not claim a new independent cohort. It reweights the same held-out predictions. The legacy 0.7 pp claim from real_tcga_large is retired.
