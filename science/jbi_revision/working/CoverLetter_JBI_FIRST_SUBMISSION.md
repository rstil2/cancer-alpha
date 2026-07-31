# Cover letter — JBI first submission

**Date:** July 25, 2026
**To:** Editor-in-Chief, *Journal of Biomedical Informatics*
**From:** R. Craig Stillwell, PhD — Independent Scholar (craig.stillwell@gmail.com)

---

Dear Editor,

Please consider the manuscript "Experimental Design Dominates Model Architecture in Multi-Modal Cancer Classification: A Translational Bioinformatics Analysis Across Small-n and Large-n Regimes" for publication as an Original Research article in the Journal of Biomedical Informatics.

This submission addresses a methodological question with direct consequences for translational bioinformatics practice: when human multi-modal datasets are small, class-imbalanced, and clinically heterogeneous, does model architecture or experimental design determine predictive performance? Using two complementary TCGA-based studies, the manuscript shows that data curation and design choices—balanced sampling, leakage control, class-imbalance handling, and multi-modal integration—dominate architectural sophistication across both small-n and larger balanced regimes.

The empirical results are clinically grounded and include an explicit robustness check against artificial class balance. In Study 1, LightGBM with SMOTE achieved 95.0 ± 5.4% balanced accuracy on 158 real patient samples and 92.1% external validation accuracy on independent ICGC ARGO data, outperforming transformer architectures by 11.8 percentage points. In Study 2, using 1,248 real balanced TCGA samples without synthetic augmentation, classical models converged at 97.2–98.4%, with logistic regression matching LightGBM at 98.4%, while deep models continued to underperform. An imbalance stress test (§3.8) trained on balanced data and evaluated under natural TCGA prevalence showed only a 0.7 percentage-point drop in balanced accuracy (96.4% → 95.7%), indicating that Study 2 performance is not an artefact of perfect class balance alone.

I believe the paper fits JBI for three reasons. First, it is a translational bioinformatics study on human multi-modal molecular data rather than a purely algorithmic exercise. Second, it offers methodological novelty through a unified analysis that combines cross-regime empirical comparison, VC-dimension and bias-variance theory, and explicit validation of SMOTE manifold preservation. Third, it emphasises interpretability, external validation, and honest limits: Study 2 is held-out TCGA rather than a second independent cohort, and Study 1 versus Study 2 panels differ slightly by design.

The manuscript should interest JBI readers in translational bioinformatics, machine learning for healthcare, and evaluation of predictive models under practical data constraints. Its central message is straightforward: for many biomedical datasets, better experimental design yields greater gains than more complex architectures.

This manuscript is original, has not been published previously, and is not under consideration elsewhere. Analysis code is available at https://github.com/rstil2/cancer-alpha (canonical pipeline: src/pipeline/). A provisional patent application related to methods in this work was filed but has lapsed; no patent is in force. The author declares no other competing interests.

Thank you for your consideration.


Sincerely,

R. Craig Stillwell, PhD
Independent Scholar
craig.stillwell@gmail.com
