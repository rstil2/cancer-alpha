#!/usr/bin/env python3
"""Build audited CMPB Study 2-only manuscript package from nested/leakage-free results."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt

AUDIT = Path(__file__).resolve().parents[1]
REBUILD = Path(__file__).resolve().parent
OUT = REBUILD / "cmpb_audited_package"
FIG = REBUILD / "figures"

_S2_NESTED = AUDIT / "reruns" / "study2_nested_cv" / "nested_cv_summary.json"
_S2_LEAKFREE = AUDIT / "reruns" / "study2_leakage_free" / "leakage_free_summary.json"
_S2_AWARE = AUDIT / "reruns" / "study2" / "leakage_aware_results.json"

NESTED = json.loads(_S2_NESTED.read_text()) if _S2_NESTED.exists() else None
S2 = json.loads((_S2_LEAKFREE if _S2_LEAKFREE.exists() else _S2_AWARE).read_text())
BIB = json.loads((AUDIT / "claims" / "bibliography_retained.json").read_text())

TITLE = (
    "Leakage-free evaluation of classical multi-modal classifiers "
    "on balanced TCGA cancer types"
)


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _nested_sentence() -> str:
    if not NESTED:
        return (
            "Repeated nested cross-validation of the full selection procedure is reported "
            "in the companion audit package when available."
        )
    return (
        f"Repeated nested cross-validation (5 outer folds × 3 repeats) of the full "
        f"train-only selection procedure yielded outer-test balanced accuracy "
        f"{_pct(NESTED['outer_ba_mean'])} ± {_pct(NESTED['outer_ba_std'])} "
        f"(95% CI {_pct(NESTED['outer_ba_ci95'][0])}–{_pct(NESTED['outer_ba_ci95'][1])})."
    )


def add_refs(doc: Document) -> list[str]:
    """Append numbered references; return list for in-text markers."""
    # Order used in manuscript body
    refs = [
        (
            "Weinstein JN, Collisson EA, Mills GB, et al. The Cancer Genome Atlas Pan-Cancer "
            f"analysis project. Nat Genet. 2013;45:1113-1120. doi:{BIB['weinstein']['doi']}"
        ),
        (
            "Hoadley KA, Yau C, Hinoue T, et al. Cell-of-origin patterns dominate the molecular "
            f"classification of 10,000 tumors from 33 types of cancer. Cell. 2018;173:291-304.e6. "
            f"doi:{BIB['hoadley']['doi']}"
        ),
        (
            "Li Y, Kang K, Krahn JM, et al. A comprehensive genomic pan-cancer classification "
            f"using The Cancer Genome Atlas gene expression data. BMC Genomics. 2017;18:508. "
            f"doi:{BIB['li']['doi']}"
        ),
        (
            "Mostavi M, Chiu YC, Huang Y, Chen Y. Convolutional neural network models for cancer "
            f"type prediction based on gene expression. BMC Med Genomics. 2020;13(Suppl 5):44. "
            f"doi:{BIB['mostavi']['doi']}"
        ),
        (
            "Grinsztajn L, Oyallon E, Varoquaux G. Why do tree-based models still outperform deep "
            f"learning on tabular data? arXiv. 2022. doi:{BIB['grinsztajn']['doi']}"
        ),
        (
            "Shwartz-Ziv R, Armon A. Tabular data: deep learning is not all you need. "
            f"Inf Fusion. 2022;81:84-90. doi:{BIB['shwartz']['doi']}"
        ),
        (
            "McElfresh D, Khandagale S, Valverde J, et al. When do neural nets outperform boosted "
            f"trees on tabular data? arXiv. 2023. doi:{BIB['melfresh']['doi']}"
        ),
        (
            "Borisov V, Leemann T, Seßler K, et al. Deep neural networks and tabular data: a survey. "
            f"IEEE Trans Neural Netw Learn Syst. 2024;35:7499-7519. doi:{BIB['borisov']['doi']}"
        ),
        (
            "Chen T, Guestrin C. XGBoost: a scalable tree boosting system. In: Proceedings of the "
            f"22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. "
            f"2016:785-794. doi:{BIB['xgb']['doi']}"
        ),
        (
            "Ke G, Meng Q, Finley T, et al. LightGBM: a highly efficient gradient boosting decision "
            "tree. In: Advances in Neural Information Processing Systems 30 (NeurIPS 2017). "
            "https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html"
        ),
        (
            f"Breiman L. Random forests. Mach Learn. 2001;45:5-32. doi:{BIB['breiman']['doi']}"
        ),
        (
            "Hastie T, Tibshirani R, Friedman J. The Elements of Statistical Learning. 2nd ed. "
            "New York: Springer; 2009. ISBN: 978-0-387-84857-0."
        ),
        (
            f"Sondka Z, Bamford S, Cole CG, et al. The COSMIC Cancer Gene Census. Nat Rev Cancer. "
            f"2018;18:696-705. doi:{BIB['sondka']['doi']}"
        ),
        (
            f"Topol EJ. High-performance medicine: the convergence of human and artificial "
            f"intelligence. Nat Med. 2019;25:44-56. doi:{BIB['topol']['doi']}"
        ),
    ]
    doc.add_heading("References", level=1)
    for i, text in enumerate(refs, start=1):
        doc.add_paragraph(f"[{i}] {text}")
    return refs


def build_manuscript() -> Path:
    champ = S2.get("champion_by_cv", "XGBoost")
    champ_ba = S2["results"][champ]["test_balanced_accuracy"]
    lr_ba = S2["results"]["LogisticRegression"]["test_balanced_accuracy"]
    lgb_ba = S2["results"]["LightGBM"]["test_balanced_accuracy"]
    rf_ba = S2["results"]["RandomForest"]["test_balanced_accuracy"]
    xgb_ba = S2["results"]["XGBoost"]["test_balanced_accuracy"]
    pr = S2["prevalence_reweight"]
    shuf = S2["shuffled_label_control"]
    n_feat = S2.get("n_features", 4063)

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)

    doc.add_heading(TITLE, level=0)
    p = doc.add_paragraph()
    run = p.add_run("R. Craig Stillwell, PhD")
    run.bold = True
    doc.add_paragraph("Independent Scholar")
    doc.add_paragraph("Correspondence: craig.stillwell@gmail.com")
    doc.add_paragraph(
        "Prior submission CMPB-D-26-05600 was withdrawn after an author-requested internal "
        "reproducibility audit. This manuscript reports only audited classical-model analyses "
        "with train-only feature selection, scaling, and nested evaluation."
    )
    doc.add_paragraph(
        "Keywords: multi-modal learning; cancer classification; nested cross-validation; "
        "gradient boosting; TCGA; leakage; experimental design"
    )

    # Abstract
    doc.add_heading("Abstract", level=1)
    doc.add_paragraph(
        "Background and Objective: Multi-modal cancer genomics classifiers are often framed as "
        "architecture contests. We instead evaluate whether classical models remain competitive "
        "on a balanced TCGA eight-cancer task when feature selection, scaling, and model choice "
        "are nested inside training partitions [5–8,14]."
    )
    doc.add_paragraph(
        f"Methods: Primary-tumor TCGA samples with expression, methylation, and mutation data "
        f"were intersected and balanced to 156 patients per class (n=1,248; eight cancer types) "
        f"[1,2]. Wide feature matrices were extracted without cohort-wide top-k filtering. "
        f"Within each training partition we selected the top 2,000 genes and 2,000 CpG probes by "
        f"variance, concatenated 63 a priori mutation features [13], fit StandardScaler on "
        f"training rows only, and compared logistic regression, random forests [11], XGBoost [9], "
        f"and LightGBM [10]. The primary estimand is repeated nested cross-validation "
        f"(5 outer folds × 3 repeats) of this full procedure. A locked 80/20 split provides "
        f"continuity with prior leakage-free single-split results. Deep transformer baselines "
        f"are not claimed."
    )
    nested_txt = _nested_sentence()
    doc.add_paragraph(
        f"Results: {nested_txt} On the locked holdout, training-CV champion {champ} reached "
        f"{_pct(champ_ba)} balanced accuracy; logistic regression {_pct(lr_ba)}, XGBoost "
        f"{_pct(xgb_ba)}, LightGBM {_pct(lgb_ba)}, and random forest {_pct(rf_ba)}. "
        f"A shuffled-label control was near chance ({_pct(shuf['test_balanced_accuracy'])}; "
        f"chance {_pct(shuf['expected_chance'])}). Prevalence-weighted recall on locked-split "
        f"champion predictions was {_pct(pr['prevalence_weighted_recall'])} "
        f"(Δ {pr['delta_pp']:+.2f} pp vs macro recall)."
    )
    doc.add_paragraph(
        "Conclusions: Under leakage-free nested evaluation, classical multi-modal classifiers "
        "achieve high and tightly clustered balanced accuracy on this balanced TCGA task. "
        "The contribution is methodological: a reproducible train-only selection protocol and "
        "negative controls, not a claim of clinical deployment readiness or architecture supremacy."
    )

    # Introduction
    doc.add_heading("1. Introduction", level=1)
    doc.add_paragraph(
        "The Cancer Genome Atlas (TCGA) has enabled pan-cancer molecular classification across "
        "dozens of tumor types [1,2]. Prior computational studies report strong cancer-type "
        "prediction from gene expression and related modalities [3,4]. Parallel literature on "
        "tabular machine learning finds that carefully tuned tree ensembles and linear models "
        "often match or exceed deep networks on moderate-sized structured datasets [5–8]. "
        "Translating these observations to multi-modal genomics requires leakage-aware "
        "evaluation: variance filters, imputers, and scalers fit on the full cohort can "
        "inflate held-out accuracy [12]."
    )
    doc.add_paragraph(
        "An earlier manuscript submitted to this journal (CMPB-D-26-05600) mixed reproducible "
        "classical results with unsupported deep-learning comparisons and a legacy imbalance "
        "stress test that could not be tied to the Study 2 feature matrices. After withdrawing "
        "that submission, we rebuilt the analysis around a single primary question: when "
        "feature selection, scaling, and model selection are confined to training data and "
        "assessed by nested cross-validation, do classical multi-modal classifiers remain "
        "high-performing and mutually competitive on a balanced eight-cancer TCGA task?"
    )
    doc.add_paragraph(
        "We do not claim that experimental design universally dominates architecture, nor do "
        "we report Study 2 multilayer perceptron or TabTransformer results. We also omit a "
        "prior small-n Study 1 analysis that used proxy modalities and overlapping patients; "
        "it is outside the scope of this methods paper."
    )

    # Methods
    doc.add_heading("2. Methods", level=1)
    doc.add_heading("2.1 Data and cohort", level=2)
    doc.add_paragraph(
        "RNA-seq STAR gene counts, SeSAMe methylation beta values, and masked somatic "
        "mutations were obtained for TCGA primary tumors via the NCI Genomic Data Commons "
        "(projects BRCA, COAD, HNSC, LIHC, LUAD, LUSC, PRAD, STAD) [1]. File-to-patient "
        "mapping and local availability are recorded in data/file_patient_mapping.csv. "
        "Patients present in all three modalities formed the multimodal intersection "
        "(n=1,432). We then subsampled 156 patients per cancer type with a fixed seed "
        "(random_state=42), yielding a balanced cohort of 1,248 patients. No SMOTE or other "
        "synthetic oversampling was used."
    )
    doc.add_heading("2.2 Feature construction", level=2)
    doc.add_paragraph(
        "Expression features were log2(TPM+1) protein-coding genes present in >90% of "
        "expression samples, retained as a wide matrix (3,468 × 19,938) before any "
        "top-k filter. Methylation features used the shared probe universe across a "
        "pilot set of files, dropped probes with >10% missingness, median-imputed "
        "remaining missing values, and stored a wide float16 matrix (3,443 × 23,615). "
        "Mutation features comprised 63 a priori cancer-gene indicators [13]. "
        "Top-2,000 gene and probe selection by variance was deferred until after each "
        "training partition was defined (Section 2.3)."
    )
    doc.add_heading("2.3 Leakage-free evaluation and nested cross-validation", level=2)
    doc.add_paragraph(
        "Primary protocol (nested CV, Tier A-strict): for each of 3 repeats and 5 "
        "stratified outer folds, the outer-training partition alone was used to (i) select "
        "top-2,000 genes and probes by variance, (ii) fit StandardScaler, and (iii) choose "
        "among logistic regression, random forest, XGBoost, and LightGBM by 3-fold inner "
        "cross-validation in which steps (i)–(ii) were refit on every inner-training fold. "
        "The inner champion was refit on the full outer-training partition and scored on "
        "the outer-test fold. The estimand is the mean ± SD of outer-test balanced accuracy "
        "across 15 outer scores, with a normal-approximation 95% confidence interval."
    )
    doc.add_paragraph(
        "Continuity protocol (locked split): an 80/20 stratified split (seed 42; 998/250) "
        "with the same train-only selection and scaling rules, champion selected by "
        "5-fold training CV, provides a single held-out table comparable to earlier "
        "leakage-aware audits. Fixed hyperparameters are listed in the code "
        "(src/pipeline/nested_cv_utils.py); LightGBM uses a frozen auditable configuration "
        "rather than Optuna on the evaluation set."
    )
    doc.add_heading("2.4 Controls and sensitivity analyses", level=2)
    doc.add_paragraph(
        "We report (a) shuffled-label controls under both locked-split and nested protocols, "
        "expecting chance performance near 12.5% for eight classes; (b) prevalence-weighted "
        "recall applied to held-out confusion matrices using approximate population weights "
        "(exploratory; not a new natural-prevalence cohort); and (c) Jaccard stability of "
        "selected genes/probes across outer folds."
    )
    doc.add_heading("2.5 What is not claimed", level=2)
    doc.add_paragraph(
        "We do not claim Study 2 deep neural baselines, paired significance tests against "
        "unavailable deep models, VC/PAC numerical sample-complexity thresholds, external "
        "multi-omic validation outside TCGA, or the retired legacy −0.7 pp imbalance stress "
        "test that used a different anonymous matrix."
    )
    doc.add_heading("2.6 Software", level=2)
    doc.add_paragraph(
        "Analyses used Python 3.13 with pandas, NumPy, scikit-learn, LightGBM, and XGBoost "
        "(requirements-pipeline.txt). Code: https://github.com/rstil2/cancer-alpha "
        "(src/pipeline/). Audited artifacts: science/audit_2026-07-30/."
    )

    # Results
    doc.add_heading("3. Results", level=1)
    doc.add_heading("3.1 Nested cross-validation", level=2)
    if NESTED:
        doc.add_paragraph(
            f"Across 15 outer evaluations, mean balanced accuracy was "
            f"{_pct(NESTED['outer_ba_mean'])} ± {_pct(NESTED['outer_ba_std'])} "
            f"(95% CI {_pct(NESTED['outer_ba_ci95'][0])}–{_pct(NESTED['outer_ba_ci95'][1])}). "
            f"Outer-fold champions were {NESTED.get('champion_counts', {})}. "
            f"Mean pairwise Jaccard similarity of selected gene sets was "
            f"{NESTED.get('gene_jaccard_mean')}; for probes, "
            f"{NESTED.get('probe_jaccard_mean')}. "
            f"The nested shuffled-label control mean was "
            f"{_pct(NESTED['shuffled_label_control']['outer_ba_mean']) if NESTED.get('shuffled_label_control') else 'n/a'} "
            f"(chance {_pct(NESTED['shuffled_label_control']['expected_chance']) if NESTED.get('shuffled_label_control') else '12.5%'})."
        )
    else:
        doc.add_paragraph(
            "Nested CV outputs were not yet available when this package was generated; "
            "see science/audit_2026-07-30/reruns/study2_nested_cv/ after the scheduled run."
        )
    fp = FIG / "figure3_nested_cv.png"
    if fp.exists():
        doc.add_picture(str(fp), width=Inches(5.8))
        doc.add_paragraph(
            "Figure 1. Nested CV outer-test balanced accuracy across repeats and folds."
        )
    fp = FIG / "figure1_study2_classical.png"
    if fp.exists():
        doc.add_picture(str(fp), width=Inches(5.8))
        doc.add_paragraph(
            "Figure 2. Locked-split classical models under train-only feature selection and scaling."
        )

    doc.add_heading("3.2 Locked-split continuity", level=2)
    table = doc.add_table(rows=1, cols=4)
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    hdr[0].text = "Model"
    hdr[1].text = "Training CV BA"
    hdr[2].text = "Test BA"
    hdr[3].text = "Notes"
    for name, r in S2["results"].items():
        row = table.add_row().cells
        row[0].text = name
        row[1].text = f"{r['cv_mean']*100:.1f}% ± {r['cv_std']*100:.1f}"
        row[2].text = f"{r['test_balanced_accuracy']*100:.1f}%"
        row[3].text = "CV champion" if name == champ else ""
    doc.add_paragraph(
        f"On the locked 80/20 split ({n_feat} features after train-only top-2000 filters), "
        f"training-CV champion {champ} achieved {_pct(champ_ba)} held-out balanced accuracy. "
        f"Test scores for all four models lay between {_pct(min(lgb_ba, rf_ba))} and "
        f"{_pct(max(lr_ba, xgb_ba, champ_ba))}. We interpret this as tight clustering under a "
        "shared leakage-free protocol, not as statistical equivalence."
    )
    fp = FIG / "figure2_confusion_champion.png"
    if fp.exists():
        doc.add_picture(str(fp), width=Inches(5.5))
        doc.add_paragraph(f"Figure 3. Locked-split confusion matrix for CV champion ({champ}).")
    fp = FIG / "figure4_original_vs_audited.png"
    if fp.exists():
        doc.add_picture(str(fp), width=Inches(5.8))
        doc.add_paragraph(
            "Figure 4. Scaler-only audit versus train-only feature-selection locked-split test BA."
        )

    doc.add_heading("3.3 Negative control and prevalence sensitivity", level=2)
    doc.add_paragraph(
        f"Locked-split shuffled-label balanced accuracy was {_pct(shuf['test_balanced_accuracy'])} "
        f"(chance ≈ {_pct(shuf['expected_chance'])}), indicating that the high accuracies are "
        f"not an artifact of label-independent structure alone. Prevalence-weighted recall on "
        f"the same champion predictions was {_pct(pr['prevalence_weighted_recall'])} versus "
        f"macro recall {_pct(pr['balanced_accuracy'])} (Δ {pr['delta_pp']:+.2f} pp). This "
        "reweights existing predictions and is not an independent natural-cohort validation."
    )

    # Discussion
    doc.add_heading("4. Discussion", level=1)
    doc.add_paragraph(
        "These results align with tabular-learning evidence that classical models are strong "
        "baselines on structured biomedical features when evaluation is careful [5–8]. "
        "Nested CV addresses optimism from fitting variance filters and scalers before the "
        "cross-validation used for model selection. The locked split remains useful for "
        "continuity with prior audits but is secondary to the nested estimand."
    )
    doc.add_paragraph(
        "High accuracy on balanced TCGA cancer types is expected given strong tissue-of-origin "
        "and expression structure [2–4]. Our contribution is therefore the evaluation protocol "
        "and the demonstration that four classical models remain competitive after leakage "
        "controls—not a claim of clinical-grade diagnosis or superiority over all deep models."
    )

    doc.add_heading("5. Limitations", level=1)
    for item in [
        "Internal TCGA validation only; no independent external multi-omic cohort.",
        "Upstream methylation NA filtering and median imputation were fit on the full "
        "extracted cohort before nested CV (disclosed residual preprocessing limitation).",
        "Random stratified folds do not block on submitting center or batch.",
        "Fixed hyperparameters; inner Optuna was not enabled in the primary nested protocol.",
        "Prevalence analysis reweights predictions and is exploratory.",
        "Study 1 (small-n, proxy modalities) was removed and is not claimed here.",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    doc.add_heading("6. Conclusions", level=1)
    doc.add_paragraph(
        "Under a leakage-free nested evaluation protocol, classical multi-modal classifiers "
        "achieve high and tightly clustered balanced accuracy on a balanced eight-cancer TCGA "
        "task. Reproducible train-only feature selection, scaling, model selection, and "
        "negative controls should be reported alongside accuracy claims in similar settings."
    )

    doc.add_heading("Data and code availability", level=1)
    doc.add_paragraph(
        "Pipeline code: https://github.com/rstil2/cancer-alpha (Apache-2.0). "
        "Audited metrics, predictions, and checksums: science/audit_2026-07-30/ and the "
        "GitHub Release tagged for this audit (CC BY 4.0 for documentation and eligible "
        "derived open-access matrices). Raw TCGA files remain subject to GDC/NIH policies; "
        "users must not attempt re-identification [1]."
    )

    doc.add_heading("Ethics statement", level=1)
    doc.add_paragraph(
        "This study analyzed de-identified open-access TCGA data from the NCI Genomic Data "
        "Commons. No additional human-subjects approval was required for secondary analysis "
        "of public open-access data."
    )

    doc.add_heading("Funding", level=1)
    doc.add_paragraph("This work received no specific external funding.")

    doc.add_heading("CRediT authorship contribution statement", level=1)
    doc.add_paragraph(
        "R. Craig Stillwell: Conceptualization; Data curation; Formal analysis; Investigation; "
        "Methodology; Software; Validation; Visualization; Writing – original draft; "
        "Writing – review & editing."
    )

    doc.add_heading(
        "Declaration of generative AI and AI-assisted technologies in the manuscript preparation process",
        level=1,
    )
    doc.add_paragraph(
        "During preparation of this work the author used Cursor for editing, formatting, and "
        "analysis-code scaffolding. The author reviewed and edited the content and takes full "
        "responsibility. Generative AI is not listed as an author."
    )

    doc.add_heading("Competing interests", level=1)
    doc.add_paragraph(
        "Provisional patent application No. 63/847,316 lapsed; no patent is in force. "
        "No other competing interests. The author is not an editor of this journal."
    )

    add_refs(doc)

    path = OUT / "Combined_Manuscript_AUDITED.docx"
    OUT.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    return path


def build_cover_letter() -> Path:
    doc = Document()
    doc.add_paragraph("Editors")
    doc.add_paragraph("Computer Methods and Programs in Biomedicine")
    doc.add_paragraph("")
    doc.add_paragraph("Dear Editors,")
    doc.add_paragraph("")
    doc.add_paragraph(
        f'Please consider the manuscript "{TITLE}" for publication as an original research article.'
    )
    doc.add_paragraph(
        "This work relates to withdrawn submission CMPB-D-26-05600. Withdrawal was "
        "author-requested after an internal audit found that prior deep-learning comparisons "
        "and a legacy imbalance stress test were not reproducible from the canonical Study 2 "
        "pipeline. The present manuscript is substantially rebuilt: Study 1 was removed; "
        "unsupported deep baselines and theory claims were omitted; and evaluation uses "
        "train-only feature selection/scaling with repeated nested cross-validation."
    )
    if NESTED:
        doc.add_paragraph(
            f"On 1,248 balanced TCGA samples, nested CV outer-test balanced accuracy was "
            f"{_pct(NESTED['outer_ba_mean'])} ± {_pct(NESTED['outer_ba_std'])}. "
            "The scientific contribution is a leakage-free computational evaluation protocol "
            "for multi-modal classical classifiers, with open code and audited artifacts."
        )
    else:
        doc.add_paragraph(
            "The scientific contribution is a leakage-free computational evaluation protocol "
            "for multi-modal classical classifiers, with open code and audited artifacts."
        )
    doc.add_paragraph(
        "This work is original, not under consideration elsewhere, and analysis code is "
        "available at https://github.com/rstil2/cancer-alpha. Upon acceptance we request "
        "the subscription licence ($0 APC)."
    )
    doc.add_paragraph("")
    doc.add_paragraph("Sincerely,")
    doc.add_paragraph("R. Craig Stillwell, PhD")
    doc.add_paragraph("Independent Scholar")
    doc.add_paragraph("craig.stillwell@gmail.com")
    path = OUT / "CoverLetter_AUDITED.docx"
    doc.save(path)
    return path


def build_text_assets():
    lines = [
        "Leakage-free nested evaluation of classical multi-modal TCGA classifiers.",
        "Train-only top-2000 gene/probe selection and scaling inside nested CV.",
    ]
    if NESTED:
        lines.append(
            f"Nested outer BA {_pct(NESTED['outer_ba_mean'])} ± {_pct(NESTED['outer_ba_std'])} "
            f"(5×3); locked-split models cluster ~97–99%."
        )
    else:
        lines.append(
            f"Locked-split classical models {_pct(S2['results']['LightGBM']['test_balanced_accuracy'])}–"
            f"{_pct(S2['results']['LogisticRegression']['test_balanced_accuracy'])} test BA."
        )
    lines += [
        "Unsupported Study 2 deep baselines and legacy −0.7 pp imbalance test omitted.",
        "Study 1 removed; focus is reproducible evaluation methodology.",
    ]
    (OUT / "highlights.txt").write_text("\n".join(lines) + "\n")

    sos = Document()
    sos.add_heading("Statement of Significance", level=1)
    t = sos.add_table(rows=3, cols=2)
    t.style = "Table Grid"
    t.rows[0].cells[0].text = "Problem"
    t.rows[0].cells[1].text = (
        "Multi-modal cancer classifiers are often compared without nesting feature "
        "selection and scaling inside training partitions."
    )
    t.rows[1].cells[0].text = "What this paper adds"
    t.rows[1].cells[1].text = (
        "A leakage-free nested-CV protocol showing classical models remain high-performing "
        "and tightly clustered on balanced TCGA multi-modal data, with open audited artifacts."
    )
    t.rows[2].cells[0].text = "Who would benefit"
    t.rows[2].cells[1].text = (
        "Methodologists and bioinformaticians designing reproducible multi-modal genomics benchmarks."
    )
    sos.save(OUT / "Statement_of_Significance_AUDITED.docx")

    ci = Document()
    ci.add_heading("Declaration of competing interests", level=1)
    ci.add_paragraph(f"Manuscript: {TITLE}")
    ci.add_paragraph(
        "Provisional patent No. 63/847,316 lapsed; no patent in force. No other competing "
        "interests. Author is not an editor of CMPB."
    )
    ci.save(OUT / "Declaration_of_Competing_Interests.docx")


def build_checklist():
    text = f"""# Audited CMPB package checklist

**Do not upload** `science/cmpb_submission/` (withdrawn CMPB-D-26-05600).

## Package contents
- [x] Combined_Manuscript_AUDITED.docx (Study 2 only)
- [x] CoverLetter_AUDITED.docx (discloses prior ID)
- [x] Statement_of_Significance_AUDITED.docx
- [x] Declaration_of_Competing_Interests.docx
- [x] highlights.txt
- [x] Figures from audited JSON only
- [x] Bibliography restricted to live-verified DOIs / ISBN / NeurIPS proceedings URL

## Before contacting CMPB
- [ ] Ask journal office: reinstate CMPB-D-26-05600 vs new submission
- [ ] Confirm GitHub Release URL in Data availability
- [ ] Author proofread of regenerated DOCX
- [ ] Optional: graphical abstract (do not reuse withdrawn GA)

## Scientific framing
Primary contribution = leakage-free nested evaluation methodology, not raw accuracy.
"""
    (OUT / "SUBMISSION_CHECKLIST.md").write_text(text)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for fig in FIG.glob("*.png"):
        shutil.copy2(fig, OUT / fig.name)
    ms = build_manuscript()
    cl = build_cover_letter()
    build_text_assets()
    build_checklist()
    readme = f"""# Audited CMPB rebuild package (Study 2 only)

**Do not confuse with** `science/cmpb_submission/` (withdrawn CMPB-D-26-05600).

Title: {TITLE}

| File | Role |
|------|------|
| `Combined_Manuscript_AUDITED.docx` | Study 2 methods manuscript |
| `CoverLetter_AUDITED.docx` | Cover letter with prior-ID disclosure |
| `Statement_of_Significance_AUDITED.docx` | Significance |
| `Declaration_of_Competing_Interests.docx` | Competing interests |
| `highlights.txt` | Highlights |
| `SUBMISSION_CHECKLIST.md` | Pre-contact checklist |
| `figure*.png` | Audited figures |

Nested source: `../reruns/study2_nested_cv/` (if present)
Locked-split source: `../reruns/study2_leakage_free/`

CMPB withdrawal confirmed. Contact journal office before upload (reinstate vs new).
"""
    (OUT / "README.md").write_text(readme)
    print("Wrote package to", OUT)
    print("Nested available:", NESTED is not None)
    print("MS", ms)
    print("CL", cl)


if __name__ == "__main__":
    main()
