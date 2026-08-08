# E-NT Phase 1 — lineage / tissue upper bound

Modality: **meth** | Cohort: **all_matched** | n=3148

Outer BA: **97.79% ± 0.39%** (95% CI 97.60–97.99%)

Protocol: Tier A-strict nested CV (train-only top-N variance FS + StandardScaler).
Champion counts: {'LogisticRegression': 15}
Feature stability: {'meth_jaccard_mean': 0.9620111860910048}

> Not a neutrality-fraction result. See CLAIM_BOUNDARIES.md.

| Repeat | Fold | Champion | Test BA |
|-------:|-----:|----------|--------:|
| 0 | 0 | LogisticRegression | 0.9839 |
| 0 | 1 | LogisticRegression | 0.9787 |
| 0 | 2 | LogisticRegression | 0.9775 |
| 0 | 3 | LogisticRegression | 0.9843 |
| 0 | 4 | LogisticRegression | 0.9723 |
| 1 | 0 | LogisticRegression | 0.9774 |
| 1 | 1 | LogisticRegression | 0.9827 |
| 1 | 2 | LogisticRegression | 0.9740 |
| 1 | 3 | LogisticRegression | 0.9795 |
| 1 | 4 | LogisticRegression | 0.9752 |
| 2 | 0 | LogisticRegression | 0.9787 |
| 2 | 1 | LogisticRegression | 0.9793 |
| 2 | 2 | LogisticRegression | 0.9787 |
| 2 | 3 | LogisticRegression | 0.9711 |
| 2 | 4 | LogisticRegression | 0.9756 |

Shuffled-label nested BA: 0.1187 (chance 0.1250)
