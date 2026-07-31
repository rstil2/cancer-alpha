#!/usr/bin/env python3
"""Fill §3.8 imbalance stress-test results into the JBI working manuscript.

Patches working/Combined_Manuscript_JBI_REVISED.docx in place (does not touch
submitted_snapshot/). Uses canonical numbers from
supplementary/imbalance_stress_test_results.json (2026-06-22 re-run).

Canonical metrics (rounded):
  Balanced test:    BA 96.4%, macro-F1 96.3%, weighted-F1 96.3%
  Imbalanced test:  BA 95.7%, macro-F1 89.8%, weighted-F1 93.9%
  Δ balanced acc:   −0.7 pp; Δ macro-F1 −6.5 pp

The older Dec-2025 claim of 97.5% (+1.1%) is superseded by this re-run.
Experiment 2 (negative-control biology shuffle) remains excluded.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.shared import Inches
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parent
WORKING = ROOT / "working" / "Combined_Manuscript_JBI_REVISED.docx"
RESULTS_JSON = ROOT / "supplementary" / "imbalance_stress_test_results.json"
FIG_SRC = Path(__file__).resolve().parents[2] / "experiments" / "results" / "imbalance_stress_test_confusion_matrices.png"
FIG_DST = ROOT / "supplementary" / "imbalance_stress_test_confusion_matrices.png"
MS_TEXT = ROOT / "supplementary" / "imbalance_stress_test_manuscript_text.txt"

LIMITATIONS_PLANNED = (
    "performance on the full imbalanced TCGA distribution may differ, "
    "and imbalance-robustness analyses are planned (see Section 3.8)."
)
LIMITATIONS_DONE = (
    "performance on the full imbalanced TCGA distribution was assessed in "
    "an imbalance stress test (Section 3.8) that showed only a 0.7 percentage-point drop "
    "in balanced accuracy under natural TCGA prevalence (96.4% → 95.7%), with a larger "
    "macro-F1 drop (−6.5 pp) concentrated in rare classes."
)

SECTION_38 = (
    "3.8 Sensitivity to Class Imbalance (Study 2). To assess whether Study 2's "
    "balanced subsampling inflates performance relative to natural TCGA prevalence, "
    "we trained LightGBM on a balanced cohort (150 samples per cancer type) and "
    "evaluated on (1) a stratified balanced test set and (2) a test set resampled to "
    "natural TCGA prevalence (BRCA 30%, LUAD 18%, PRAD 15%, COAD 12%, LUSC 10%, "
    "HNSC 8%, STAD 4%, LIHC 3%; script: experiments/imbalance_stress_test.py). "
    "Balanced test: balanced accuracy 96.4%, macro-F1 96.3%, weighted-F1 96.3%. "
    "Imbalanced test: balanced accuracy 95.7%, macro-F1 89.8%, weighted-F1 93.9% "
    "(Δ balanced accuracy −0.7 percentage points; Δ macro-F1 −6.5 percentage points). "
    "The near-stable balanced accuracy under real-world prevalence indicates that "
    "Study 2's high accuracy is not an artefact of perfect class balance; the larger "
    "macro-F1 drop reflects expected difficulty on rare classes (STAD, LIHC). "
    "Confusion matrices are shown in Supplementary Figure S_imbalance."
)

DISCUSSION_PARA = (
    "Generalisation to imbalanced distributions. Because Study 2 used stratified "
    "subsampling to equal class sizes, a natural concern is that reported accuracy "
    "reflects artificial balance rather than transferable signal. An imbalance stress "
    "test (Section 3.8) trained LightGBM on the balanced cohort and evaluated on a "
    "test partition matching natural TCGA prevalence. Balanced accuracy fell only "
    "0.7 percentage points (96.4% → 95.7%), while macro-F1 declined 6.5 percentage "
    "points, as expected when rare classes (STAD ~4%, LIHC ~3%) dominate the "
    "unweighted average. Weighted-F1 remained high (93.9%). These results support "
    "interpreting Study 2 performance as robust to clinically realistic class "
    "imbalance, not as a design artefact of perfect balance alone."
)

FIG_CAPTION = (
    "Supplementary Figure S_imbalance. Confusion matrices for the imbalance stress "
    "test: balanced test distribution (left) versus natural TCGA prevalence (right). "
    "LightGBM trained on balanced data; rows are true labels, columns predicted labels."
)


def insert_paragraph_after(paragraph: Paragraph, text: str = "") -> Paragraph:
    new_p = OxmlElement("w:p")
    paragraph._p.addnext(new_p)
    new_para = Paragraph(new_p, paragraph._parent)
    if text:
        new_para.add_run(text)
    return new_para


def load_metrics() -> dict:
    data = json.loads(RESULTS_JSON.read_text())
    bal = data["balanced"]
    imb = data["imbalanced"]
    rob = data["robustness"]
    return {
        "bal_ba": round(100 * bal["balanced_accuracy"], 1),
        "bal_macro": round(100 * bal["macro_f1"], 1),
        "bal_wt": round(100 * bal["weighted_f1"], 1),
        "imb_ba": round(100 * imb["balanced_accuracy"], 1),
        "imb_macro": round(100 * imb["macro_f1"], 1),
        "imb_wt": round(100 * imb["weighted_f1"], 1),
        "ba_drop_pp": round(100 * rob["balanced_accuracy_drop"], 1),
        "macro_drop_pp": round(100 * rob["macro_f1_drop"], 1),
    }


def write_manuscript_text(m: dict) -> None:
    wt_drop = round(m["bal_wt"] - m["imb_wt"], 1)
    text = f"""### Robustness to Class Imbalance (Imbalance Stress Test)

To address concerns that balanced experimental design might artificially inflate
performance, we trained LightGBM on a balanced cohort (150 samples per cancer type)
and evaluated on (1) a stratified balanced test set and (2) a test set resampled to
natural TCGA prevalence (BRCA 30%, LUAD 18%, PRAD 15%, COAD 12%, LUSC 10%, HNSC 8%,
STAD 4%, LIHC 3%).

| Test Distribution | Balanced Accuracy | Macro-F1 | Weighted-F1 |
|-------------------|-------------------|----------|-------------|
| Balanced (equal class sizes) | {m['bal_ba']}% | {m['bal_macro']}% | {m['bal_wt']}% |
| Imbalanced (natural prevalence) | {m['imb_ba']}% | {m['imb_macro']}% | {m['imb_wt']}% |
| Change | −{m['ba_drop_pp']} pp | −{m['macro_drop_pp']} pp | −{wt_drop} pp |

Source: science/jbi_revision/supplementary/imbalance_stress_test_results.json (2026-06-22 re-run).
The Dec-2025 draft claim of 97.5% (+1.1%) is superseded by this reproducible re-run.
Experiment 2 (feature-shuffle negative control) remains excluded from the manuscript.
"""
    MS_TEXT.write_text(text)


def main() -> None:
    m = load_metrics()
    assert m["bal_ba"] == 96.4, m
    assert m["imb_ba"] == 95.7, m
    write_manuscript_text(m)

    if not WORKING.exists():
        raise FileNotFoundError(WORKING)
    if not FIG_SRC.exists():
        raise FileNotFoundError(FIG_SRC)
    shutil.copy2(FIG_SRC, FIG_DST)

    doc = Document(str(WORKING))
    edits = 0
    section_para = None
    discussion_anchor = None
    already_has_discussion = False
    already_has_figure = False

    for para in doc.paragraphs:
        t = para.text
        if t.strip().startswith("3.8 Sensitivity to Class Imbalance"):
            section_para = para
        if LIMITATIONS_PLANNED in t:
            para.clear()
            para.add_run(t.replace(LIMITATIONS_PLANNED, LIMITATIONS_DONE))
            edits += 1
        if t.strip().startswith("5.1 Limitations"):
            discussion_anchor = para
        if "Generalisation to imbalanced distributions" in t:
            already_has_discussion = True
        if "Supplementary Figure S_imbalance" in t and "Confusion matrices" in t:
            already_has_figure = True

    if section_para is None:
        raise RuntimeError("Could not find §3.8 paragraph")

    section_para.clear()
    section_para.add_run(SECTION_38)
    edits += 1

    if not already_has_figure:
        fig_para = insert_paragraph_after(section_para, "")
        run = fig_para.add_run()
        run.add_picture(str(FIG_DST), width=Inches(5.8))
        fig_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        insert_paragraph_after(fig_para, FIG_CAPTION)
        edits += 1

    if discussion_anchor is not None and not already_has_discussion:
        new_p = OxmlElement("w:p")
        discussion_anchor._p.addprevious(new_p)
        new_para = Paragraph(new_p, discussion_anchor._parent)
        new_para.add_run(DISCUSSION_PARA)
        edits += 1

    doc.save(str(WORKING))
    print(f"Saved: {WORKING}")
    print(f"Edits: {edits}")
    print(f"Figure: {FIG_DST}")
    print(f"Manuscript text: {MS_TEXT}")
    print(
        f"Metrics: bal BA={m['bal_ba']}%, imb BA={m['imb_ba']}%, "
        f"ΔBA=−{m['ba_drop_pp']} pp, Δmacro=−{m['macro_drop_pp']} pp"
    )


if __name__ == "__main__":
    main()
