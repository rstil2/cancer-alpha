# Experiments

Robustness and supplementary analyses for the manuscript.

**Numbering trap:** “Experiment 1 / 2” is used in three different ways — see [`EXP1_VS_EXP2.md`](EXP1_VS_EXP2.md). Short version: the imbalance stress test and the pathway-shuffle negative control are **different experiments**; Exp 2 is **not** an earlier run of Exp 1.

| Script | Purpose | Results |
|--------|---------|---------|
| [`imbalance_stress_test.py`](imbalance_stress_test.py) | **Exp 1 (revision doc):** Train balanced → test natural prevalence | [results JSON](results/imbalance_stress_test_results.json) — **include in MS** |
| [`negative_control_biology_test.py`](negative_control_biology_test.py) | **Exp 2 (revision doc):** Shuffle feature columns / pathway proxy | [results JSON](results/negative_control_biology_test_results.json) — **exclude from MS** |
| [`cup_validation.py`](cup_validation.py) | Historical CUP simulation (SciReports era) | Not in current public claims |
| [`subtype_prediction.py`](subtype_prediction.py) | Subtype classification | SciReports supplement |

Run imbalance test (requires `data/real_tcga_large/` locally):

```bash
python experiments/imbalance_stress_test.py
```
