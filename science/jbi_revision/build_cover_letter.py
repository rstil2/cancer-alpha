#!/usr/bin/env python3
"""Build first-submission JBI cover letter (Word)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from docx import Document
from docx.shared import Pt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "working" / "CoverLetter_JBI_FIRST_SUBMISSION.docx"
MD_OUT = ROOT / "working" / "CoverLetter_JBI_FIRST_SUBMISSION.md"

TITLE = (
    "Experimental Design Dominates Model Architecture in Multi-Modal Cancer "
    "Classification: A Translational Bioinformatics Analysis Across Small-n "
    "and Large-n Regimes"
)

BODY_PARAS = [
    (
        f'Please consider the manuscript "{TITLE}" for publication as an '
        "Original Research article in the Journal of Biomedical Informatics."
    ),
    (
        "This submission addresses a methodological question with direct consequences "
        "for translational bioinformatics practice: when human multi-modal datasets are "
        "small, class-imbalanced, and clinically heterogeneous, does model architecture "
        "or experimental design determine predictive performance? Using two complementary "
        "TCGA-based studies, the manuscript shows that data curation and design choices—"
        "balanced sampling, leakage control, class-imbalance handling, and multi-modal "
        "integration—dominate architectural sophistication across both small-n and larger "
        "balanced regimes."
    ),
    (
        "The empirical results are clinically grounded and include an explicit robustness "
        "check against artificial class balance. In Study 1, LightGBM with SMOTE achieved "
        "95.0 ± 5.4% balanced accuracy on 158 real patient samples and 92.1% external "
        "validation accuracy on independent ICGC ARGO data, outperforming transformer "
        "architectures by 11.8 percentage points. In Study 2, using 1,248 real balanced "
        "TCGA samples without synthetic augmentation, classical models converged at "
        "97.2–98.4%, with logistic regression matching LightGBM at 98.4%, while deep "
        "models continued to underperform. An imbalance stress test (§3.8) trained on "
        "balanced data and evaluated under natural TCGA prevalence showed only a "
        "0.7 percentage-point drop in balanced accuracy (96.4% → 95.7%), indicating that "
        "Study 2 performance is not an artefact of perfect class balance alone."
    ),
    (
        "I believe the paper fits JBI for three reasons. First, it is a translational "
        "bioinformatics study on human multi-modal molecular data rather than a purely "
        "algorithmic exercise. Second, it offers methodological novelty through a unified "
        "analysis that combines cross-regime empirical comparison, VC-dimension and "
        "bias-variance theory, and explicit validation of SMOTE manifold preservation. "
        "Third, it emphasises interpretability, external validation, and honest limits: "
        "Study 2 is held-out TCGA rather than a second independent cohort, and Study 1 "
        "versus Study 2 panels differ slightly by design."
    ),
    (
        "The manuscript should interest JBI readers in translational bioinformatics, "
        "machine learning for healthcare, and evaluation of predictive models under "
        "practical data constraints. Its central message is straightforward: for many "
        "biomedical datasets, better experimental design yields greater gains than more "
        "complex architectures."
    ),
    (
        "This manuscript is original, has not been published previously, and is not under "
        "consideration elsewhere. Analysis code is available at "
        "https://github.com/rstil2/cancer-alpha (canonical pipeline: src/pipeline/). "
        "A provisional patent application related to methods in this work was filed but "
        "has lapsed; no patent is in force. The author declares no other competing interests."
    ),
    "Thank you for your consideration.",
]


def write_markdown() -> None:
    today = date.today().strftime("%B %d, %Y")
    lines = [
        f"# Cover letter — JBI first submission",
        "",
        f"**Date:** {today}",
        "**To:** Editor-in-Chief, *Journal of Biomedical Informatics*",
        "**From:** R. Craig Stillwell, PhD — Independent Scholar (craig.stillwell@gmail.com)",
        "",
        "---",
        "",
        "Dear Editor,",
        "",
    ]
    lines.extend(p + "\n" for p in BODY_PARAS)
    lines.extend(
        [
            "",
            "Sincerely,",
            "",
            "R. Craig Stillwell, PhD",
            "Independent Scholar",
            "craig.stillwell@gmail.com",
            "",
        ]
    )
    MD_OUT.write_text("\n".join(lines))


def build_docx() -> None:
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)

    today = date.today().strftime("%B %d, %Y")
    for line in [
        today,
        "Editor-in-Chief",
        "Journal of Biomedical Informatics",
        "",
        "Dear Editor,",
        "",
    ]:
        doc.add_paragraph(line)

    for para in BODY_PARAS:
        doc.add_paragraph(para)

    doc.add_paragraph("")
    doc.add_paragraph("Sincerely,")
    doc.add_paragraph("")
    doc.add_paragraph("R. Craig Stillwell, PhD")
    doc.add_paragraph("Independent Scholar")
    doc.add_paragraph("craig.stillwell@gmail.com")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    write_markdown()
    build_docx()
    print(f"Wrote {MD_OUT}")
