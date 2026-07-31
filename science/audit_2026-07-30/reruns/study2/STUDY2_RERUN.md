# Study 2 leakage-aware re-evaluation

Champion by **training CV**: **XGBoost**
Test balanced accuracy: **0.9801**

## Comparison to original artifact (global scaler / test-set champion)

| Model | Original test BA | Audited test BA | Δ pp |
|-------|------------------|-----------------|------|
| LightGBM | 0.9841 | 0.9720 | -1.21 |
| XGBoost | 0.9801 | 0.9801 | +0.00 |
| RandomForest | 0.9720 | 0.9720 | +0.00 |
| LogisticRegression | 0.9841 | 0.9841 | +0.00 |

Shuffled-label control BA: 0.1124 (chance ≈ 0.125)

## Prevalence reweight (no resampling)
- Balanced accuracy (macro recall): 0.9801
- Prevalence-weighted recall: 0.9865
- Δ: 0.64 pp

## Remaining leakage
UNRESOLVED: top-2000 gene/probe selection already baked into pickles (global). Requires step2/2b refactor for full leakage-free claim.
