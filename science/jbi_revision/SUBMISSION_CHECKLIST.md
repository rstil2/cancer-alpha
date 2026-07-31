# JBI first-submission checklist

**Journal:** *Journal of Biomedical Informatics* (Elsevier)  
**Guide for authors:** https://www.sciencedirect.com/journal/journal-of-biomedical-informatics/publish/guide-for-authors  
**Submit:** Editorial Manager (JBI)

**Status:** Ready to assemble — **not yet submitted** (as of 2026-07-25)

---

## Files to upload

| Item | Location | Ready? |
|------|----------|--------|
| Main manuscript (editable Word) | `working/Combined_Manuscript_JBI_REVISED.docx` | ✓ (includes §3.8 + figure) |
| Cover letter | `working/CoverLetter_JBI_FIRST_SUBMISSION.docx` | ✓ |
| Graphical abstract | `../Graphical_Abstract_JBI.png` (also PDF in `../jbi_submission/`) | ✓ (May 2026 asset) |
| Statement of Significance | In MS Introduction table **and** `../Statement_of_Significance_JBI.docx` | ✓ |
| Highlights (if portal asks) | Optional — draft from Abstract conclusions | — |

Packaged mirror (refresh after rebuilds): `science/jbi_submission/`

---

## JBI content requirements (verify in working MS before upload)

| Requirement | Target | Notes |
|-------------|--------|-------|
| Article type | Original Research | Cover letter states this |
| Structured abstract | Objective / Methods / Results / Conclusion ≤300 words | Check headings match portal |
| Body structure | Intro → Related Work → Methods → Results → Discussion → Conclusion | ✓ |
| Body word count | ≤6,000 (excl. refs/abstract as per guide) | Spot-check before upload |
| Figures + tables | ≤8 combined | Count before upload |
| Statement of Significance | Table at end of Introduction (≤150 words across cells) | ✓ |
| Graphical abstract | Required | Upload PNG/PDF |
| Keywords | 1–7 | Present in MS |
| Competing interests | Required | Provisional patent lapsed language |
| Generative AI disclosure | Required if used | AI Tools Disclosure section present |
| Ethics | Public de-identified TCGA/ICGC | Ethics Statement present |
| Data / code availability | Canonical `src/pipeline/` | Updated in working MS |

---

## Scientific points to keep honest at first submission

- **Primary story:** experimental design dominates architecture across small-n and large-n regimes.
- **Imbalance stress test (§3.8):** BA 96.4% → 95.7% (−0.7 pp) under natural TCGA prevalence — include; do **not** cite the superseded Dec-2025 97.5% figure.
- **Experiment 2 (feature-shuffle negative control):** do **not** include.
- **Study 1 numbers in the MS** currently match the 2026-06-21 baseline (95.0% CV / 92.1% ICGC). Reproduced pipeline numbers differ — see `supplementary/CANONICAL_RESULTS.md`. Decide before upload whether to keep baseline numbers or switch to reproduced values with an explicit note.

---

## At Editorial Manager

- [ ] Create / log into Elsevier Editorial Manager for JBI
- [ ] Select **Original Research Article**
- [ ] Paste title, abstract, keywords from working MS
- [ ] Upload **Word** manuscript (not only PDF)
- [ ] Upload cover letter
- [ ] Upload graphical abstract
- [ ] Enter author: R. Craig Stillwell; affiliation Independent Scholar; email craig.stillwell@gmail.com
- [ ] Declare competing interests (provisional lapsed)
- [ ] Disclose generative AI assistance (Cursor) for editing/code if asked
- [ ] Suggest reviewers (optional; prepare 2–3 if portal asks)
- [ ] Confirm not under consideration elsewhere
- [ ] Submit and save confirmation email / manuscript ID below

---

## After submit — fill in

| Field | Value |
|-------|-------|
| Submission date | |
| Manuscript ID | |
| Exact files uploaded | |
| Snapshot archived to | |

---

## Rebuild commands

```bash
cd /Users/stillwell/projects/cancer-alpha/science/jbi_revision
python3 apply_revisions.py
python3 fill_imbalance_section.py
python3 build_cover_letter.py
python3 sync_submission_package.py
```
