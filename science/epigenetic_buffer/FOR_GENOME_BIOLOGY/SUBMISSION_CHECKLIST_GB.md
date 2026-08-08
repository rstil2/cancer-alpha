# Genome Biology submission package — E-NT

Target: *Genome Biology* (Method article)  
Portal: https://www.editorialmanager.com/gemb/ (BMC/Springer Nature; confirm current link at journal site)  
Manuscript: [`../COMBINED_MANUSCRIPT.md`](../COMBINED_MANUSCRIPT.md) / [`../COMBINED_MANUSCRIPT.docx`](../COMBINED_MANUSCRIPT.docx)  
Cover letter: [`COVER_LETTER_GB.txt`](COVER_LETTER_GB.txt)

## Upload checklist

- [ ] Main manuscript DOCX (or PDF from DOCX)
- [ ] Figures 1A–1C, 2, 3 as separate high-res PNG/PDF (`../figures/`)
- [ ] Cover letter (`COVER_LETTER_GB.txt`)
- [ ] Declarations complete in manuscript (Ethics N/A; Consent N/A; Data; Competing; Funding none; Contributions; Acknowledgements N/A)
- [ ] Code release URL live: https://github.com/rstil2/cancer-alpha/releases/tag/v2026.08.08-ent-gb
- [ ] Corresponding author email: craig.stillwell@gmail.com
- [ ] Request discretionary APC waiver at submission (independent scholar; funding none)
- [ ] Confirm abstract ≤250 words (current ~242)
- [ ] Do **not** mention prior journal submissions in cover letter or forms

## Article type

**Method** — E-NT protocol + locked TCGA/DepMap results.

## Data freeze

- Locked PanCan33 matrices assembled **2026-08-07**
- Matched-cohort manifest **2026-08-08** (`data/ent_pancan33/matched_manifest.json`)
- Source: NCI GDC SeSAMe level-3 betas + matched TCGA multi-omics; DepMap 24Q4 Chronos (Figshare+ doi:10.25452/figshare.plus.27993248.v1)

## APC note

Genome Biology APC applies on acceptance. Independent scholar with funding none → request discretionary waiver **at submission**.

## Rebuild DOCX

```bash
bash science/epigenetic_buffer/build_combined_manuscript.sh
```
