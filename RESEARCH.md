# Oncura — Research entry point

**Start here** for manuscript-aligned numbers, reproduction, and what *not* to cite from this repo.

> **2026-07-30 audit:** CMPB-D-26-05600 was withdrawn. Prefer nested-CV Study 2 results in [`docs/CANONICAL.md`](docs/CANONICAL.md). Rebuild package: [`science/audit_2026-07-30/manuscript_rebuild/cmpb_audited_package/`](science/audit_2026-07-30/manuscript_rebuild/cmpb_audited_package/). Do **not** resubmit `science/cmpb_submission/`. CMPB return options are prepared in [`science/audit_2026-07-30/CMPB_RETURN_MEMO.md`](science/audit_2026-07-30/CMPB_RETURN_MEMO.md) (do not send until you decide).

The public [README](README.md) leads with **Study 2**. Official numbers: [docs/CANONICAL.md](docs/CANONICAL.md).

| Question | Answer |
|----------|--------|
| What is the paper about? | Leakage-free nested evaluation of classical multi-modal TCGA classifiers |
| Where are we now? | **Withdrawn** CMPB-D-26-05600; nested CV done; audited Study 2-only package ready |
| Canonical numbers | [docs/CANONICAL.md](docs/CANONICAL.md) — nested BA **97.38% ± 1.12%** |
| Claim registry | [science/audit_2026-07-30/claims/CLAIM_REGISTRY.md](science/audit_2026-07-30/claims/CLAIM_REGISTRY.md) |
| Reproduce Study 2 (prefer) | `step2` → `step2b` → [`step4_nested_cv.py`](src/pipeline/step4_nested_cv.py) |
| Locked-split continuity | [`step4_leakage_free.py`](src/pipeline/step4_leakage_free.py) |
| Study 1 scripts (not in rebuilt MS) | `python src/pipeline_study1/run_all.py` |
| Interactive UI demo (not paper data) | [demo/](demo/) |

## Study 2 vs Study 1

| | Study 1 (historical scripts) | Study 2 (manuscript) |
|---|---------|---------|
| n | 158 | 1,248 |
| Features | 110 (105 without outcome clinical) | 4,063 |
| Balance | SMOTE | Real subsampling |
| Best (audited) | Drop-outcome **81.9% ± 2.2%** CV | Nested **97.38% ± 1.12%**; locked XGBoost **98.0%** |
| In rebuilt MS? | **No** | **Yes** |

## Repository zones

```
src/pipeline/             ← canonical Study 2 (paper)
src/pipeline_study1/      ← Study 1 script map (out of MS scope)
science/audit_2026-07-30/ ← audit + claim registry + rebuild package
experiments/              ← legacy imbalance RETIRED as Study 2 evidence
demo/                     ← UI demo, NOT manuscript reproduction
```

## License

- Code: Apache-2.0 (`LICENSE`)
- Documentation / eligible derived open-access matrices: CC BY 4.0 (`LICENSE-DOCS.md`)
- See `NOTICE` for TCGA/GDC attribution and lapsed provisional patent status

## Preprint

[bioRxiv 10.1101/2025.07.22.666135](https://www.biorxiv.org/content/10.1101/2025.07.22.666135v1)

## Citation

See [README.md](README.md#citation).
