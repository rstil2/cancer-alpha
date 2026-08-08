# Tumor–normal limma DMR screen

- Method: **limma lmFit + eBayes on M-values**; BH adj.P; |Δβ|≥ threshold on beta scale
- Types: **17** | consensus (≥2 types): **4195** probes → **4265** genes

## Per-type

 cancer_type n_tumor n_normal n_dmr    frac_dmr
   TCGA-BLCA     412       21  1652 0.070124798
   TCGA-BRCA     455       39  1439 0.061083284
   TCGA-COAD     408       70  2152 0.091349011
   TCGA-ESCA     185       16   733 0.031114696
   TCGA-HNSC     457       41  1226 0.052041769
   TCGA-KIRC     535      359   440 0.018677307
   TCGA-KIRP     291       50   461 0.019568724
   TCGA-LIHC     377       50  1290 0.054758468
   TCGA-LUAD     416       37   964 0.040920282
   TCGA-LUSC     437       62  1197 0.050810765
     TCGA-OV     592       12  1522 0.064606503
   TCGA-PAAD     184       10   434 0.018422617
   TCGA-PRAD     450       45  1142 0.048476102
   TCGA-READ     165       12  2234 0.094829782
   TCGA-STAD     443       27   884 0.037524408
   TCGA-THCA     450       45    93 0.003947704
   TCGA-UCEC     547       47  2169 0.092070634

## Concordance with Welch/BH consensus

- Probes: Welch **4211**, limma **4195**, intersect **4195**, Jaccard **0.9962**
- Genes: Welch **4278**, limma **4265**, intersect **4265**, Jaccard **0.9970**
- Limma consensus is a near-subset of Welch (identical thresholds: |Δβ|≥0.2, FDR 0.05, ≥2 types).
