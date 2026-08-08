# E-NT Phase 1 — lineage / tissue upper bound

Modality: **meth** | Cohort: **all_matched** | n=8710

Outer BA: **92.78% ± 1.28%** (95% CI 92.13–93.42%)

Protocol: Tier A-strict nested CV (train-only top-N variance FS + StandardScaler).
Champion counts: {'LogisticRegression': 15}
Feature stability: {'meth_jaccard_mean': 0.9763178519608572}

> Not a neutrality-fraction result. See CLAIM_BOUNDARIES.md.

| Repeat | Fold | Champion | Test BA |
|-------:|-----:|----------|--------:|
| 0 | 0 | LogisticRegression | 0.9295 |
| 0 | 1 | LogisticRegression | 0.9333 |
| 0 | 2 | LogisticRegression | 0.9319 |
| 0 | 3 | LogisticRegression | 0.9350 |
| 0 | 4 | LogisticRegression | 0.9197 |
| 1 | 0 | LogisticRegression | 0.9213 |
| 1 | 1 | LogisticRegression | 0.9251 |
| 1 | 2 | LogisticRegression | 0.9299 |
| 1 | 3 | LogisticRegression | 0.9067 |
| 1 | 4 | LogisticRegression | 0.9494 |
| 2 | 0 | LogisticRegression | 0.9363 |
| 2 | 1 | LogisticRegression | 0.9318 |
| 2 | 2 | LogisticRegression | 0.9463 |
| 2 | 3 | LogisticRegression | 0.9029 |
| 2 | 4 | LogisticRegression | 0.9177 |

Shuffled-label nested BA: 0.0302 (chance 0.0303)
