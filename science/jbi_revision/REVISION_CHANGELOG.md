# Changelog vs baseline draft (2026-06-21)

**Context:** This manuscript has **not** been submitted to JBI yet.  
`submitted_snapshot/` is a frozen **baseline draft** used by `apply_revisions.py`, not a journal receipt.

All submission-facing edits live in `working/Combined_Manuscript_JBI_REVISED.docx`.  
Baseline files in `submitted_snapshot/` are left unchanged so rebuilds stay reproducible.

---

## Administrative / compliance

| Item | Baseline draft | Working (first-submission) |
|------|----------------|----------------------------|
| AI disclosure journal | "JAIR policy" | Elsevier / JBI policy |
| Competing interests | Provisional patent active | Provisional lapsed; no patent in force |
| Ethics statement | Missing | Added (TCGA/ICGC public de-identified data) |
| Author contributions | Missing | Added (single author) |
| Data availability | Generic GitHub link | Canonical `src/pipeline/` + reproduction guide |

---

## Language / claims (tone-down)

| Location | Change |
|----------|--------|
| Title | Multi-**Model** → Multi-**Modal** |
| Abstract conclusions | Removed "clinical-grade" and "approaches perfect classification" |
| §4.7 heading | "Near-Perfect" → "High-Accuracy" |
| Introduction | "clinical-grade performance" → "high performance in the small-n regime" |
| Discussion §5 | Removed "approaches Bayes error"; explicit 95.0% / 98.4% |
| Conclusion | "clinical-grade" → "high balanced accuracy" |
| Biomarker | KLK4 → KLK3 |

---

## Scientific transparency

| Item | Change |
|------|--------|
| §5.1 Limitations | Expanded: Study 2 is internal TCGA held-out only; balanced subsampling caveat; Study 1 vs 2 cohort differences; SMOTE scope; VC bounds approximate; CUP not validated |
| §3.8 (filled 2026-07-25) | Imbalance stress test **with results**: BA 96.4% → 95.7% (−0.7 pp); macro-F1 96.3% → 89.8% (−6.5 pp); weighted-F1 93.9% on natural prevalence. Figure S_imbalance embedded. Discussion paragraph added. Exp 2 (negative-control shuffle) excluded. |

---

## Not changed relative to baseline (optional before first submission)

- Original figure set from baseline draft (imbalance figure is *added* in working/ only)
- Study 1 numerical results in body text (95.0%, 92.1% ICGC) — still baseline; see `supplementary/CANONICAL_RESULTS.md` if switching to reproduced values
- Reference list
- Deep learning baseline numbers (MLP 93.6%, TabTransformer 91.6%)
- VC dimension theoretical section (may soften further if editors/reviewers challenge)

---

## Supplementary / docs updated (2026-06-23)

| File | Change |
|------|--------|
| `docs/CANONICAL.md` | Submitted vs reproduced Study 1 table; ICGC 25% partial |
| `supplementary/CANONICAL_RESULTS.md` | Section A (baseline MS) vs B (pipeline); guidance |
| `supplementary/REPRODUCTION_GUIDE.md` | Study 1 reproduction section added |

`submitted_snapshot/` remains the rebuild baseline only.

---

## Imbalance stress test completion (2026-07-25)

| Item | Status |
|------|--------|
| Re-run `experiments/imbalance_stress_test.py` | Done (2026-06-22 results JSON) |
| Canonical numbers | BA 96.4% → 95.7% (−0.7 pp); **not** the Dec-2025 97.5% claim |
| Fill §3.8 in working docx | Done (`fill_imbalance_section.py`) |
| Embed confusion-matrix figure | Done |
| Discussion paragraph | Done (before §5.1) |
| Limitations “planned” → completed | Done |
| Anticipated editor questions | Updated with numbers |
| Experiment 2 (negative control) | Remains **excluded** |

```bash
cd science/jbi_revision
python3 fill_imbalance_section.py
```

---

## Optional follow-ups before first upload

- [x] Run imbalance stress test and insert results into §3.8 / Discussion
- [ ] Decide Study 1 numbers: keep baseline 95.0%/92.1% **or** switch to reproduced values (`CANONICAL_RESULTS.md` §B)
- [ ] Add supplementary table with TCGA sample UUIDs for Study 2
- [ ] Re-run `step4b_benchmark_architectures.py` if refreshing complexity–accuracy R²
- [ ] Suggested reviewers list (if portal asks)
- [ ] Sync `../jbi_submission/` package and submit via Editorial Manager

---

## Regenerate working docx from baseline

```bash
cd science/jbi_revision && python3 apply_revisions.py && python3 fill_imbalance_section.py && python3 build_cover_letter.py
```

Edit `REPLACEMENTS` in `apply_revisions.py` to add further find-replace rules, then re-run.
