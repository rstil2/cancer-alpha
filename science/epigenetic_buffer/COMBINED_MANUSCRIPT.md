# Type and purity conditioning reclassifies over a third of consensus cancer DMRs as confound-driven and prioritizes CRISPR-essential genes

R. Craig Stillwell¹\*  
¹Independent Scholar  

\*Correspondence: craig.stillwell@gmail.com

**Article type:** Method  
**Target journal:** *Genome Biology*

---

## Abstract

Tumor–normal differentially methylated regions (DMRs) are a standard way to nominate cancer epigenetic alterations, yet differential status conflates lineage identity, cellular composition, and possible selection [1–3]. We develop an Epigenetic Neutrality Test (E-NT) that conditions array methylation on cancer type, somatic burden, and ABSOLUTE purity, then asks what remains.

Of 4,211 consensus TCGA tumor–normal DMR probes, **36.4%** lose differential status after type+purity residualization (limma sensitivity **43.7%**). Under the same null, mean residual variance remains high (~71% in exploratory analyses; **72.2%** under cross-validation). Local nonsynonymous density—gene-overlapping or ±50 kb windows—does not displace global tumor mutational burden as a somatic term.

Genes nominated from residual methylation (n=2,402 in DepMap 24Q4 Chronos) are more CRISPR-dependent than genes from raw tumor–normal DMRs (Δ = −0.247) and from type+purity-conditioned remaining DMRs (Δ = −0.252). Holding out cancer types before nomination preserves the enrichment (median Δ = −0.193; 5/5 repeats, one-sided *P* < 0.05). Nominal Mann–Whitney *P* values are extreme (*P* ≈ 10⁻¹²² and 10⁻¹¹⁷) but should not be read as false-discovery rates under gene–gene dependence; the Δ effect sizes and type-holdout replication are the evidence that carry the claim.

A substantial minority of reported cancer DMRs are therefore confound-attributable under a locked conditioning estimand, while residual prioritization improves functional enrichment relative to unconditioned DMR nomination. Genome-wide >90% neutrality is not claimed.

**Keywords:** DNA methylation; differentially methylated regions; tumor purity; cancer epigenomics; DepMap; CRISPR dependency; TCGA

---

## Background

DNA methylation is among the strongest molecular correlates of tissue identity in cancer [1]. The same profiles are routinely mined for tumor–normal or cross-type DMRs and read as candidate epigenetic drivers—promoter silencing, enhancer rewiring, or other selected states [2]. That reading is often right for individual loci and often wrong as a genome-wide default: purity and composition vary systematically across TCGA [3], and cell-of-origin structure dominates pan-cancer molecular taxonomy [1]. High accuracy at predicting cancer type from methylation therefore does not imply that most probe-level variance, or most DMR calls, is functionally selected.

Three questions are usually collapsed. First, how accurately can methylation recover cancer type under leakage-controlled nested cross-validation? Second, after conditioning on lineage, somatic load, and purity, how much methylation variance remains—and what fraction of consensus cancer DMRs lose status? Third, do residual nominations outperform unconditioned DMR gene sets on an orthogonal functional assay, DepMap Chronos CRISPR dependency [4,5]?

We treat these as an Epigenetic Neutrality Test. For each probe *i* and tumor sample we fit an additive decomposition of the methylation beta value

**βᵢ = *L* + *M* + *T* + ε,**

where *L* is cancer type, *M* is somatic burden (tumor mutational burden with or without copy-number summaries), *T* is ABSOLUTE purity [6], and ε is the residual. Probe–gene mapping uses updated Infinium annotation [7]. DMRs that lose differential status after type+purity residualization are termed *buffer* (confound-attributable): borrowing the evolutionary-genetics sense of buffering against a background field, we mean methylation differences explained by lineage and purity rather than residual locus-specific signal. Buffer prevalence is estimated only within the consensus tumor–normal DMR universe—not as a genome-wide claim that most cancer methylation is neutral.

---

## Results

### Most average probe variance survives the additive null

On matched multi-omics cohorts (23,558 probes; n=3,840 tumors for the mutation+purity null), mean exploratory variance shares on the beta scale were approximately 28% lineage, less than 1% global mutational or copy-number burden or purity, and ~71% residual, with substantial probe-to-probe dispersion (Figure 1). Partition-confined cross-validated residual fractions averaged **72.2%** across all probes and **57.9%** within the tumor–normal DMR universe. Replacing global log–tumor mutational burden with cis-genic or genomic-window (±50 kb) nonsynonymous counts did not improve the somatic term (mean incremental *R*² 0.039% and 0.042% versus 0.294%). Probe×burden, probe×purity, and probe×copy-number interactions, and random-forest alternatives, failed to improve tissue prediction over additive or linear baselines.

![**Figure 1.** (A) Unconditioned DMR selection retains lineage and purity confounds. (B) E-NT conditions on lineage, somatic load, and purity before residual prioritization and DepMap testing. (C) Probe-level variance shares (mean ± SD across probes) under mutation-only, mutation+CNV, and mutation+purity nulls.](figures/fig1a_ent_schematic.png)

![**Figure 1C.** Probe-level lineage, somatic, purity, and residual variance shares (mean ± SD) across the three nulls.](figures/fig1b_variance_decomposition.png)

### Methylation predicts cancer type at a high ceiling that is not variance explained

Leakage-controlled nested cross-validation recovered cancer type from methylation at 92.8% ± 1.3% balanced accuracy on PanCan33 (n=8,710; 33 types), with shuffled labels near chance, and at 97.7% ± 1.2% (balanced; n=1,248) and 97.8% ± 0.4% (all-matched; n=3,148) on eight-type continuity cohorts (Figure 2). These prediction ceilings establish that methylation carries strong lineage information; they are not interchangeable with probe-level *R*² shares under E-NT.

![**Figure 2.** (A) Nested-CV methylation→cancer-type balanced accuracy versus shuffled-label controls across eight- and 33-type cohorts (dashed lines: chance). (B) Outer-fold scores for PanCan33 all-matched (33 types).](figures/fig2_nested_cv_integrity.png)

### Residual candidates outperform DMR genes on DepMap dependency

Residual candidates were nominated at the probe level (top residual decile among lineage-significant sites) and mapped to genes as the unique Zhou-annotated symbols linked to those probes; a gene entered the set if any linked probe was a residual candidate. In DepMap Public 24Q4 Chronos [5,8], those genes (n=2,402) had mean gene effect **−0.290**. Relative to raw tumor–normal DMR gene controls, Δ = −0.247 (nominal one-sided Mann–Whitney *P* = 5.22×10⁻¹²²); relative to type+purity-conditioned remaining DMR genes, Δ = −0.252 (*P* = 1.07×10⁻¹¹⁷); relative to lineage-dominated controls, Δ = −0.206 (Figure 3). Lineage controls are genes from lineage-dominated, non-residual probes; DMR-proxy controls are genes from top-decile lineage-*R*² probes that are not residual candidates. Genes are not independent—pathway membership, paralogy, co-expression, and shared chromatin state induce correlation—so these nominal *P* values are not false-discovery estimates. The claim rests on the Δ effect sizes and on type-holdout replication: nominating residuals after holding out ~25% of cancer types preserved enrichment across five repeats (median Δ = −0.193; 5/5 one-sided *P* < 0.05), arguing against a signal driven by a few dominant lineages.

![**Figure 3.** Distributions of mean Chronos gene effects for E-NT residual candidates versus lineage controls (lineage-dominated, non-residual probes), DMR-proxy controls (top-decile lineage *R*², non-residual probes), raw tumor–normal DMR genes, and type+purity-conditioned remaining DMR genes (more negative = stronger dependency).](figures/fig3_depmap_dependency.png)

### Over a third of consensus cancer DMRs lose status after field conditioning

Across 17 TCGA types with adequate Solid Tissue Normals (n=968), Welch tests with Benjamini–Hochberg false-discovery control [9] and an effect-size filter (|Δβ̄| ≥ 0.2, *q* < 0.05, recurrence in ≥2 types) yielded **4,211** consensus DMR probes. Residualizing combined tumor and normal betas on cancer type and ABSOLUTE purity (normals assigned purity=1), then repeating the same call rules, left **2,679** probes—**36.4%** of the raw consensus set are buffer (confound-attributable). Limma empirical-Bayes analysis of the same residuals [10] gave **43.7%** buffer on the identical universe. Remaining calls are still not equivalent to drivers; they are simply DMRs that survive field conditioning.

---

## Discussion

Unconditioned DMRs remain a default prior for epigenetic “hits,” yet they mix tissue memory, purity, and selection [2,3]. Under a locked DMR-universe estimand, **36.4%** of consensus tumor–normal DMRs lose status after type+purity conditioning. That fraction is large enough to change how DMR lists are used for nomination—and too specific to inflate into a genome-wide >90% neutrality slogan. Survival after conditioning is likewise not evidence of selection.

E-NT residual prioritization concentrates CRISPR dependency relative to both raw and conditioned DMR gene sets. Effect sizes and type-holdout replication, rather than the magnitude of nominal Mann–Whitney *P* values under gene dependence, support stability of that enrichment. Negative controls reinforce the additive null: local mutation density does not rescue the somatic term, and simple interaction or tree-based expansions do not earn their complexity for tissue prediction.

Several limitations bound interpretation. Cancer type is a coarse lineage proxy. Assigning Solid Tissue Normals purity *T* = 1 is a modeling convenience: adjacent normals can contain stroma, immune infiltrate, or field defects, so residualization may incompletely remove composition effects in the normal compartment. Additive fits and Welch screens used beta values for direct interpretability of |Δβ̄| ≥ 0.2; beta heteroscedasticity near 0/1 is a recognized limitation relative to *M*-value models (raw limma sensitivity screens used *M*-values with a beta-scale effect filter). Full-sample and cross-validated residual shares answer related but distinct questions. Region-level callers such as DSS or BSmooth were not applied. Secondary tissue-prediction interaction models used stratified cross-validation rather than the full nested protocol. DepMap contrasts are gene-level averages of intrinsic essentiality in cultured models and do not establish probe causality or microenvironment-dependent selection in primary tumors. Matched non-TCGA multi-omics external validation is unavailable here. Within those bounds, the operational implication is direct: residualize on lineage and purity before treating cancer DMRs as functional nominations.

---

## Conclusions

Type and purity conditioning reclassifies over a third of consensus TCGA tumor–normal DMRs as confound-attributable buffer under a locked estimand. Residual methylation after the same null enriches for CRISPR dependency relative to raw and conditioned DMR gene sets, with type-holdout support. Residualize before treating cancer DMRs as functional nominations.

---

## Methods

TCGA PanCan33 SeSAMe level-3 beta values [11] were obtained from the NCI Genomic Data Commons (GDC; https://portal.gdc.cancer.gov/). Locked feature matrices were assembled on **2026-08-07**, with the matched-cohort manifest timestamped **2026-08-08** (`data/ent_pancan33/matched_manifest.json`). Probes with ≤10% missingness across retained tumors were kept; remaining missing values were imputed with probe-wise medians (locked matrix: 9,482 tumors × 23,558 probes). Additive E-NT decompositions and Welch tumor–normal screens were fit on that beta scale; the effect-size gate |Δβ̄| ≥ 0.2 is therefore directly interpretable in beta units. Raw limma tumor–normal sensitivity screens used *M*-values (*M* = log₂[β/(1−β)]) with the same beta-scale |Δβ̄| filter [10]; conditioned limma prevalence used type+purity residualized betas. Probe–gene mapping used Zhou Infinium annotation [7]. ABSOLUTE purity estimates [6] were joined by TCGA case barcode without fabricating values; normals in tumor–normal contrasts were assigned purity=1. Tumor mutational burden, with optional copy-number summaries, supplied the somatic term.

Methylation→type models used leakage-controlled nested cross-validation: outer stratified folds with shuffled-label controls; within each outer training partition, top-variance probe selection and StandardScaler were fit on training samples only and refit inside inner-fold model selection before outer-test scoring. (Global probe-wise median imputation for the locked matrix precedes this nesting.) Variance shares and residual candidates used additive type + somatic (±purity) nulls on matched multi-omics cohorts; residual candidates were the top residual decile among lineage-significant probes. Genes for DepMap were unique annotated symbols linked to those probes (multi-gene annotation fields expanded; union over probes mapping to a gene). Consensus tumor–normal DMRs required |Δβ̄| ≥ 0.2, Benjamini–Hochberg *q* < 0.05 [9], and recurrence in ≥2 of 17 types with adequate Solid Tissue Normals. Primary buffer prevalence reapplied those rules after type+purity residualization (Welch), with limma as a sensitivity analysis. DepMap contrasts used Public 24Q4 Chronos gene effects [5,8] (mean across models per gene) and one-sided Mann–Whitney tests expecting residual candidates to be more negative; we report nominal *P* values alongside Δ and type-holdout replication rather than treating gene-level *P* as an FDR under dependence. Secondary tissue-prediction interaction and random-forest comparisons used stratified CV with half-cohort variance feature selection, not the full nested protocol above.

---

## Declarations

### Ethics approval and consent to participate

Not applicable. This study analyzed publicly available de-identified genomic datasets.

### Consent for publication

Not applicable.

### Availability of data and materials

TCGA multi-omics data were obtained from the NCI Genomic Data Commons (https://portal.gdc.cancer.gov/); locked PanCan33 matrices were assembled on 2026-08-07 (manifest 2026-08-08). Tumor purity estimates follow the PanCanAtlas ABSOLUTE mastercalls resource [6]. DepMap Public 24Q4 Chronos gene-effect scores are available from Figshare+ (doi: https://doi.org/10.25452/figshare.plus.27993248.v1) [8]. Locked E-NT summary tables and figures supporting the reported numbers are archived under `science/epigenetic_buffer/` in the project repository. Analysis code is available at https://github.com/rstil2/cancer-alpha in `src/pipeline_ent/` (release tag **v2026.08.08-ent-gb**: https://github.com/rstil2/cancer-alpha/releases/tag/v2026.08.08-ent-gb).

### Competing interests

The author declares no competing interests.

### Funding

None.

### Authors’ contributions

R. Craig Stillwell conceived the study, developed the software, performed the analyses, and wrote the manuscript (CRediT: Conceptualization, Methodology, Software, Formal analysis, Writing – original draft). The author read and approved the final manuscript.

### Acknowledgements

Not applicable.

### Authors’ information

R. Craig Stillwell, Independent Scholar. Correspondence: craig.stillwell@gmail.com.

---

## References

1. Hoadley KA, Yau C, Hinoue T, Wolf DM, Lazar AJ, Drill E, et al. Cell-of-Origin Patterns Dominate the Molecular Classification of 10,000 Tumors from 33 Types of Cancer. *Cell*. 2018;173(2):291-304.e6. doi: https://doi.org/10.1016/j.cell.2018.03.022

2. Bock C. Analysing and interpreting DNA methylation data. *Nat Rev Genet*. 2012;13(10):705-719. doi: https://doi.org/10.1038/nrg3273

3. Aran D, Sirota M, Butte AJ. Systematic pan-cancer analysis of tumour purity. *Nat Commun*. 2015;6:8971. doi: https://doi.org/10.1038/ncomms9971

4. Tsherniak A, Vazquez F, Montgomery PG, Weir BA, Kryukov G, Cowley GS, et al. Defining a Cancer Dependency Map. *Cell*. 2017;170(3):564-576.e16. doi: https://doi.org/10.1016/j.cell.2017.06.010

5. Dempster JM, Boyle I, Vazquez F, Root DE, Boehm JS, Hahn WC, Tsherniak A, McFarland JM. Chronos: a cell population dynamics model of CRISPR experiments that improves inference of gene fitness effects. *Genome Biol*. 2021;22(1):343. doi: https://doi.org/10.1186/s13059-021-02540-7

6. Carter SL, Cibulskis K, Helman E, McKenna A, Shen H, Zack T, et al. Absolute quantification of somatic DNA alterations in human cancer. *Nat Biotechnol*. 2012;30(5):413-421. doi: https://doi.org/10.1038/nbt.2203

7. Zhou W, Laird PW, Shen H. Comprehensive characterization, annotation and innovative use of Infinium DNA methylation BeadChip probes. *Nucleic Acids Res*. 2017;45(4):e22. doi: https://doi.org/10.1093/nar/gkw967

8. DepMap, Broad. DepMap 24Q4 Public. Figshare+. 2024. Dataset. doi: https://doi.org/10.25452/figshare.plus.27993248.v1

9. Benjamini Y, Hochberg Y. Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing. *J R Stat Soc Series B Stat Methodol*. 1995;57(1):289-300. doi: https://doi.org/10.1111/j.2517-6161.1995.tb02031.x

10. Ritchie ME, Phipson B, Wu D, Hu Y, Law CW, Shi W, Smyth GK. limma powers differential expression analyses for RNA-sequencing and microarray studies. *Nucleic Acids Res*. 2015;43(7):e47. doi: https://doi.org/10.1093/nar/gkv007

11. Zhou W, Triche TJ Jr, Laird PW, Shen H. SeSAMe: reducing artifactual detection of DNA methylation by Infinium BeadChips in genomic deletions. *Nucleic Acids Res*. 2018;46(20):e123. doi: https://doi.org/10.1093/nar/gky691
