# E-NT Phase 1 — lineage / tissue upper bound

Modality: **meth** | Cohort: **balanced** | n=1248

Outer BA: **97.65% ± 1.19%** (95% CI 97.05–98.25%)

Protocol: Tier A-strict nested CV (train-only top-N variance FS + StandardScaler).
Champion counts: {'LogisticRegression': 15}
Feature stability: {'meth_jaccard_mean': 0.9397197298285169}

> Not a neutrality-fraction result. See CLAIM_BOUNDARIES.md.

| Repeat | Fold | Champion | Test BA |
|-------:|-----:|----------|--------:|
| 0 | 0 | LogisticRegression | 0.9643 |
| 0 | 1 | LogisticRegression | 0.9919 |
| 0 | 2 | LogisticRegression | 0.9759 |
| 0 | 3 | LogisticRegression | 0.9637 |
| 0 | 4 | LogisticRegression | 0.9960 |
| 1 | 0 | LogisticRegression | 0.9722 |
| 1 | 1 | LogisticRegression | 0.9879 |
| 1 | 2 | LogisticRegression | 0.9599 |
| 1 | 3 | LogisticRegression | 0.9839 |
| 1 | 4 | LogisticRegression | 0.9800 |
| 2 | 0 | LogisticRegression | 0.9762 |
| 2 | 1 | LogisticRegression | 0.9839 |
| 2 | 2 | LogisticRegression | 0.9559 |
| 2 | 3 | LogisticRegression | 0.9718 |
| 2 | 4 | LogisticRegression | 0.9839 |

Shuffled-label nested BA: 0.1161 (chance 0.1250)
