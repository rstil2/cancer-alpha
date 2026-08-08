# Phase 3 — DepMap CRISPR dependency contrast

DepMap release: **24Q4** | Candidates scored: **2402** / 3153

## vs lineage-dominated controls

- Mean gene effect (candidates): **-0.2900**
- Mean gene effect (controls): **-0.0840**
- Δ mean: **-0.2060**
- Mann–Whitney one-sided p: **9.913e-72**

## vs DMR-proxy controls (top-decile lineage probes)

- Mean gene effect (DMR proxy): **-0.0654**
- Δ mean: **-0.2246**
- Mann–Whitney one-sided p: **5.629e-80**

## vs tumor–normal Welch/BH DMR controls

- Mean gene effect (TN-DMR): **-0.0431**
- Δ mean: **-0.2469**
- Mann–Whitney one-sided p: **5.221e-122**
- Genes scored: **2311** (from `tn_dmr_gene_symbols.txt`)

## vs tumor–normal limma/eBayes DMR controls

- Mean gene effect (TN-limma): **-0.0423**
- Δ mean: **-0.2477**
- Mann–Whitney one-sided p: **9.675e-123**
- Genes scored: **2307** (from `tn_limma_dmr_gene_symbols.txt`)

## vs type+purity-conditioned remaining DMR controls (punchline)

- Mean gene effect (conditioned remain): **-0.0383**
- Δ mean: **-0.2517**
- Mann–Whitney one-sided p: **1.074e-117**
- Genes scored: **2119**

## Residual ∩ conditioned-remaining (descriptive)

- Genes scored: **107**
- Mean gene effect: **-0.2372**

## vs genome-wide DepMap background

- Mean gene effect (background): **-0.1431**
- Δ mean: **-0.1468**
- Mann–Whitney one-sided p: **2.978e-63**

> Stacked punchline: residual candidates vs raw TN-DMR and vs type+purity-conditioned remaining DMRs (NEUTRALITY_ESTIMAND.md).

