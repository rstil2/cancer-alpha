#!/usr/bin/env python3
"""Generate a minimal audited manuscript skeleton (Word) from claim registry + reruns.

This is a clean rebuild scaffold — not a submission-ready paper.
"""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.shared import Pt

AUDIT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "Combined_Manuscript_AUDITED_SKELETON.docx"


def main():
    claims = json.loads((AUDIT / "claims" / "claim_registry.json").read_text())
    s2 = json.loads((AUDIT / "reruns" / "study2" / "leakage_aware_results.json").read_text())
    s1 = json.loads((AUDIT / "reruns" / "study1" / "study1_audited_results.json").read_text())
    gate = claims["decision_gate"]

    doc = Document()
    doc.add_heading(gate["title_reframe"], level=0)
    p = doc.add_paragraph()
    p.add_run("R. Craig Stillwell, PhD (Independent Scholar)").italic = True
    doc.add_paragraph("Withdrawn prior submission: CMPB-D-26-05600. This skeleton replaces that draft.")

    doc.add_heading("Abstract", level=1)
    doc.add_paragraph(
        "Background and Objective: We evaluate whether classical classifiers achieve "
        "comparable held-out performance on a balanced multi-modal TCGA eight-cancer task "
        "when scaling is fit on training data only and the champion is selected by training CV."
    )
    champ = s2["champion_by_cv"]
    ba = s2["results"][champ]["test_balanced_accuracy"]
    lr = s2["results"]["LogisticRegression"]["test_balanced_accuracy"]
    doc.add_paragraph(
        f"Methods: Study 2 uses 1,248 balanced samples (156/class) and 4,063 features "
        f"(expression + methylation + mutation). Four classical models are compared. "
        f"Gene/probe variance selection in the current feature pickles remains a documented "
        f"limitation. Study 1 is an optional small-n sensitivity analysis."
    )
    doc.add_paragraph(
        f"Results: Training-CV champion was {champ} (test balanced accuracy {ba:.1%}). "
        f"Logistic regression reached {lr:.1%} on the same held-out set. "
        f"A shuffled-label control was near chance ({s2['shuffled_label_control']['test_balanced_accuracy']:.1%}). "
        f"Legacy MLP/TabTransformer Study 2 claims and the 0.7 pp imbalance stress test are not used."
    )
    drop = s1["audited"]["drop_outcome_clinical"]
    doc.add_paragraph(
        f"Conclusions: Classical models converge under the audited Study 2 protocol. "
        f"Optional Study 1 sensitivity (outcome clinical features removed) yields "
        f"{drop['cv_mean_pct']}% ± {drop['cv_std_pct']}% CV balanced accuracy. "
        f"Causal claims that experimental design dominates deep architectures are not supported "
        f"by the present evidence."
    )

    doc.add_heading("1. Introduction", level=1)
    doc.add_paragraph(
        "Prior drafts overstated architecture comparisons and used unreproduced deep-learning "
        "baselines. This rebuild restricts claims to auditable classical-model results."
    )

    doc.add_heading("2. Methods (summary)", level=1)
    doc.add_paragraph(
        "Study 2 pipeline: src/pipeline/. Audited evaluation: "
        "science/audit_2026-07-30/rerun_study2_leakage_aware.py "
        "(train-only StandardScaler; CV champion selection; fixed LightGBM hyperparameters)."
    )
    doc.add_paragraph(
        "Unresolved: top-2000 gene/probe selection was performed globally when building "
        "feature pickles (step2/step2b). Full leakage-free feature selection requires refactor."
    )

    doc.add_heading("3. Results", level=1)
    doc.add_heading("3.1 Study 2 classical models", level=2)
    table = doc.add_table(rows=1, cols=4)
    hdr = table.rows[0].cells
    hdr[0].text = "Model"
    hdr[1].text = "CV BA"
    hdr[2].text = "Test BA"
    hdr[3].text = "Role"
    for name, r in s2["results"].items():
        row = table.add_row().cells
        row[0].text = name
        row[1].text = f"{r['cv_mean']:.3f} ± {r['cv_std']:.3f}"
        row[2].text = f"{r['test_balanced_accuracy']:.3f}"
        row[3].text = "CV champion" if name == champ else ""

    doc.add_heading("3.2 Prevalence reweight (exploratory)", level=2)
    pr = s2["prevalence_reweight"]
    doc.add_paragraph(
        f"Macro recall {pr['balanced_accuracy']:.3f}; prevalence-weighted recall "
        f"{pr['prevalence_weighted_recall']:.3f} (Δ {pr['delta_pp']} pp). "
        f"Same predictions; no patient resampling. Legacy 0.7 pp claim retired."
    )

    doc.add_heading("3.3 Study 1 sensitivity (optional)", level=2)
    doc.add_paragraph(
        f"Pinned cohort n=158. Dropping outcome clinical fields: "
        f"{drop['cv_mean_pct']}% ± {drop['cv_std_pct']}% (10×5-fold). "
        f"Fragmentomics and ICGC-named blocks are proxies."
    )

    doc.add_heading("4. Discussion", level=1)
    doc.add_paragraph(
        "Equal aggregate accuracy among classical models does not by itself prove linear "
        "geometry or an N_e* phase transition. Deep-learning comparisons are omitted until "
        "genuine implementations are run on identical patients, features, and splits."
    )

    doc.add_heading("5. Limitations", level=1)
    for lim in s2.get("limitations", []):
        doc.add_paragraph(lim, style="List Bullet")
    doc.add_paragraph("Study 1 original 158 barcode list not recovered.", style="List Bullet")
    doc.add_paragraph("No independent external multi-omic cohort for Study 2.", style="List Bullet")

    doc.add_heading("Data and code availability", level=1)
    doc.add_paragraph(
        "Audit package: science/audit_2026-07-30/. Pipelines: src/pipeline/, src/pipeline_study1/. "
        "Processed matrices require author deposit (Zenodo) before public reproduction."
    )

    doc.add_heading("Declaration of generative AI and AI-assisted technologies in the manuscript preparation process", level=1)
    doc.add_paragraph(
        "During preparation of this work the author used Cursor for editing, formatting, and "
        "analysis-code scaffolding. The author reviewed and edited the content and takes full "
        "responsibility. Generative AI is not an author."
    )

    doc.add_heading("Competing interests", level=1)
    doc.add_paragraph(
        "Provisional patent 63/847,316 lapsed; no patent in force. No other competing interests."
    )

    doc.add_heading("References", level=1)
    doc.add_paragraph(
        "[Bibliography intentionally omitted in skeleton — retain only cited entries with "
        "live-verified DOIs; see claims/citation_verification.json.]"
    )

    doc.save(OUT)
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
