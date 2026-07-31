# Study 2 nested CV (Tier A-strict)

Outer BA: **97.38% ± 1.12%** (95% CI 96.82–97.95%)
Protocol: 5 outer × 3 repeats; inner 3-fold model selection;
train-only top-2000 variance FS + StandardScaler refit inside every inner-train fold.
Champion counts: {'LogisticRegression': 9, 'XGBoost': 5, 'LightGBM': 1}
Gene Jaccard mean: 0.962074571116114
Probe Jaccard mean: 0.9421076075746213

| Repeat | Fold | Champion | Test BA |
|-------:|-----:|----------|--------:|
| 0 | 0 | LogisticRegression | 0.9681 |
| 0 | 1 | XGBoost | 0.9919 |
| 0 | 2 | LogisticRegression | 0.9842 |
| 0 | 3 | LogisticRegression | 0.9677 |
| 0 | 4 | XGBoost | 0.9759 |
| 1 | 0 | XGBoost | 0.9602 |
| 1 | 1 | LogisticRegression | 0.9677 |
| 1 | 2 | LogisticRegression | 0.9840 |
| 1 | 3 | LogisticRegression | 0.9839 |
| 1 | 4 | XGBoost | 0.9677 |
| 2 | 0 | LogisticRegression | 0.9880 |
| 2 | 1 | XGBoost | 0.9758 |
| 2 | 2 | LogisticRegression | 0.9761 |
| 2 | 3 | LightGBM | 0.9638 |
| 2 | 4 | LogisticRegression | 0.9521 |

Shuffled-label nested BA: 0.1177 (chance 0.1250)
