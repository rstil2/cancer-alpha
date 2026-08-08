# E-NT Phase 1 — lineage / tissue upper bound

Modality: **meth** | Cohort: **balanced** | n=1155

Outer BA: **90.97% ± 1.76%** (95% CI 90.08–91.86%)

Protocol: Tier A-strict nested CV (train-only top-N variance FS + StandardScaler).
Champion counts: {'LogisticRegression': 15}
Feature stability: {'meth_jaccard_mean': 0.9280236128186887}

> Not a neutrality-fraction result. See CLAIM_BOUNDARIES.md.

| Repeat | Fold | Champion | Test BA |
|-------:|-----:|----------|--------:|
| 0 | 0 | LogisticRegression | 0.9091 |
| 0 | 1 | LogisticRegression | 0.9264 |
| 0 | 2 | LogisticRegression | 0.9221 |
| 0 | 3 | LogisticRegression | 0.9264 |
| 0 | 4 | LogisticRegression | 0.9004 |
| 1 | 0 | LogisticRegression | 0.9221 |
| 1 | 1 | LogisticRegression | 0.9091 |
| 1 | 2 | LogisticRegression | 0.8701 |
| 1 | 3 | LogisticRegression | 0.9091 |
| 1 | 4 | LogisticRegression | 0.9351 |
| 2 | 0 | LogisticRegression | 0.8788 |
| 2 | 1 | LogisticRegression | 0.9048 |
| 2 | 2 | LogisticRegression | 0.9048 |
| 2 | 3 | LogisticRegression | 0.9221 |
| 2 | 4 | LogisticRegression | 0.9048 |

Shuffled-label nested BA: 0.0286 (chance 0.0303)
