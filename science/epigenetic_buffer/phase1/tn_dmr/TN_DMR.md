# Tumor–normal methylation DMR screen

- Method: **Welch t-test + BH-FDR** (Python; primary)
- Types with ≥10 Solid Tissue Normals: **17**
- Consensus DMRs (|Δβ|≥0.2, q<0.05, ≥2 type): **4211** probes → **4278** genes
- Limma sensitivity (`phase1/tn_dmr_limma/`): **4195** probes → **4265** genes; probe Jaccard **0.996** (limma ⊂ Welch)

## Per-type DMR counts

cancer_type  n_tumor  n_normal  n_dmr  frac_dmr  mean_abs_delta_dmr
  TCGA-KIRC      535       359    440  0.018677            0.252191
  TCGA-COAD      408        70   2152  0.091349            0.298004
  TCGA-LUSC      437        62   1197  0.050811            0.268764
  TCGA-KIRP      291        50    461  0.019569            0.253426
  TCGA-LIHC      377        50   1290  0.054758            0.258235
  TCGA-UCEC      547        47   2169  0.092071            0.298667
  TCGA-PRAD      450        45   1142  0.048476            0.262550
  TCGA-THCA      450        45     93  0.003948            0.263773
  TCGA-HNSC      457        41   1226  0.052042            0.258054
  TCGA-BRCA      455        39   1439  0.061083            0.263384
  TCGA-LUAD      416        37    964  0.040920            0.252592
  TCGA-STAD      443        27    884  0.037524            0.248659
  TCGA-BLCA      412        21   1652  0.070125            0.264764
  TCGA-ESCA      185        16    739  0.031369            0.244285
    TCGA-OV      592        12   1613  0.068469            0.288853
  TCGA-READ      165        12   2267  0.096231            0.305254
  TCGA-PAAD      184        10    428  0.018168            0.238591
