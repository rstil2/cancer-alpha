# Public non-TCGA methylation BA transfer

Status: **not executed in this upgrade pass**.

## Reason

Matched ICGC methylation∩mutation for E-NT is blocked ([`CLAIM_BOUNDARIES.md`](../../CLAIM_BOUNDARIES.md)). A lightweight public HM450/EPIC multi-cancer matrix suitable for methylation→tissue BA transfer was not staged locally in this session (download size / accession freeze deferred).

## Generalization used instead

Type-holdout residual nomination + DepMap enrichment: [`../type_holdout/`](../type_holdout/).

## If revisited

1. Choose one public accession (EPIC or HM450) with ≥5 tissue/cancer labels and processed betas.
2. Freeze accession + download date in Methods after live verification.
3. Run leakage-controlled meth→label BA (not full multi-omics E-NT).
4. Do **not** label the result as ICGC external multi-omics validation.
