# Experiment 1 vs Experiment 2 — clarification (2026-07-25)

There are **three different numberings** in this project. They are easy to conflate.

## A. Manuscript-revision pair (`manuscripts/EXPERIMENTAL_RESULTS_SUMMARY.md`, Dec 2025)

These are **two separate experiments**, not versions of each other.

| Label | Script | Question | Outcome |
|-------|--------|----------|---------|
| **Experiment 1** | `imbalance_stress_test.py` | Does balanced training inflate metrics vs natural TCGA prevalence? | Useful — **include** in MS (§3.8). Canonical re-run (2026-06-22): BA 96.4% → **95.7%** (−0.7 pp). |
| **Experiment 2** | `negative_control_biology_test.py` | Do shuffled “pathway” features collapse accuracy / V-score? | Inconclusive (real = shuffled = 95.2%) — **do not include**. |

They load the same `data/real_tcga_large/` table but answer different reviewer concerns and use different code paths (prevalence resampling vs column shuffle).

## B. Print labels *inside* the negative-control script

`negative_control_biology_test.py` prints:

- `EXPERIMENT 1: Real Pathway-Guided Features`
- `EXPERIMENT 2: Shuffled Pathways (Negative Control)`

Those are **two arms of Experiment 2 (A)**, not “an earlier imbalance test.” Naming collision only.

## C. Study 1 vs Study 2 (main paper)

Unrelated numbering: small-n/SMOTE sensitivity vs large balanced primary analysis.

## What is *not* true

**Exp 2 is not an earlier version of Exp 1.**  
The imbalance test’s own earlier write-up (Dec 2025 claimed imbalanced BA **97.5%**) vs the Jun 2026 re-run (**95.7%**) are two **runs of Experiment 1**, not Exp 1 vs Exp 2.

## Canonical for CMPB package

- Include: Experiment 1 (imbalance), numbers from `results/imbalance_stress_test_results.json` / `science/jbi_revision/supplementary/`.
- Exclude: Experiment 2 (feature/pathway shuffle).
