#!/usr/bin/env Rscript
# Limma sensitivity on type+purity residualized betas (prevalence estimand).
# Run from repo root:
#   Rscript src/pipeline_ent/phase1_tn_dmr_conditioned_limma.R

suppressPackageStartupMessages({
  library(limma)
  library(reticulate)
  library(jsonlite)
})

use_python("/Users/stillwell/miniconda3/envs/cancer-alpha/bin/python", required = TRUE)
root <- normalizePath(getwd())
out_dir <- file.path(root, "science/epigenetic_buffer/phase1/tn_dmr_conditioned")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

py_run_string(paste0("
import pickle, pandas as pd, numpy as np
from pathlib import Path
from numpy.linalg import lstsq
ROOT = Path(r'", root, "')
tumor = pickle.load(open(ROOT/'data/ent_pancan33/methylation_features_wide.pkl','rb'))
meta = pd.read_csv(ROOT/'data/ent_pancan33/methylation_metadata.csv')
meta['patient_id']=meta['patient_id'].astype(str)
tumor.index=tumor.index.astype(str)
meta=meta.drop_duplicates('patient_id').set_index('patient_id')
shared=tumor.index.intersection(meta.index)
tumor=tumor.loc[shared]; meta=meta.loc[shared]
probes=[c for c in tumor.columns if str(c).startswith('cg')]
tumor=tumor[probes]
normals=pickle.load(open(ROOT/'science/epigenetic_buffer/phase1/tn_dmr/normal_methylation_features.pkl','rb'))
nmeta=pd.read_csv(ROOT/'science/epigenetic_buffer/phase1/tn_dmr/normal_methylation_metadata.csv')
normals.index=nmeta['patient_id'].astype(str).values
normals=normals.reindex(columns=probes)
norm_types=pd.Series(nmeta['cancer_type'].astype(str).values, index=normals.index)
pur=pd.read_csv(ROOT/'data/ent_pancan33/purity_estimates_normalized.csv')
pur['patient_id']=pur['patient_id'].astype(str)
pur=pur.drop_duplicates('patient_id').set_index('patient_id')['purity']
t_pur=pur.reindex(tumor.index).astype(float)
keep=t_pur.notna()
tumor=tumor.loc[keep]
t_types=meta.loc[keep,'cancer_type'].astype(str)
t_pur=t_pur.loc[keep]
Y=np.vstack([tumor.to_numpy(np.float64), normals.to_numpy(np.float64)])
types=np.concatenate([t_types.values, norm_types.values])
purity=np.concatenate([t_pur.values, np.ones(len(normals))])
cats=sorted(set(types)); keep_c=cats[1:]
X=np.ones((len(types), 1+len(keep_c)+1), dtype=np.float64)
idx={c:i for i,c in enumerate(keep_c)}
for i,t in enumerate(types):
    j=idx.get(t)
    if j is not None: X[i,1+j]=1.0
p=(purity-np.nanmean(purity))/(np.nanstd(purity)+1e-8)
X[:,-1]=p
beta,_,_,_=lstsq(X, Y, rcond=None)
Yres=Y-X@beta
n_t=len(tumor)
tumor_res=pd.DataFrame(Yres[:n_t], index=tumor.index, columns=probes)
normals_res=pd.DataFrame(Yres[n_t:], index=normals.index, columns=probes)
raw=set(p for p in open(ROOT/'science/epigenetic_buffer/phase1/tn_dmr/tn_dmr_probe_ids.txt').read().split() if p)
type_counts=norm_types.value_counts()
t_counts=t_types.value_counts()
usable=[ct for ct in type_counts.index if int(type_counts[ct])>=10 and int(t_counts.get(ct,0))>=20]
print('usable', len(usable), 'raw', len(raw))
"))

raw <- readLines(file.path(root, "science/epigenetic_buffer/phase1/tn_dmr/tn_dmr_probe_ids.txt"))
raw <- raw[nzchar(raw)]
probes <- py_to_r(py$probes)
usable <- as.character(py_to_r(py$usable))
tumor_df <- py_to_r(py$tumor_res)
normals_df <- py_to_r(py$normals_res)
t_types <- py_to_r(py$t_types)
norm_types <- py_to_r(py$norm_types)
tumor_mat <- t(as.matrix(tumor_df))
norm_mat <- t(as.matrix(normals_df))
storage.mode(tumor_mat) <- "double"
storage.mode(norm_mat) <- "double"
rownames(tumor_mat) <- probes
rownames(norm_mat) <- probes
colnames(tumor_mat) <- rownames(tumor_df)
colnames(norm_mat) <- rownames(normals_df)
if (is.null(names(t_types))) names(t_types) <- colnames(tumor_mat)
if (is.null(names(norm_types))) names(norm_types) <- colnames(norm_mat)

call_mat <- matrix(FALSE, nrow = length(probes), ncol = length(usable))
rownames(call_mat) <- probes
colnames(call_mat) <- usable
fdr <- 0.05
min_abs <- 0.2
for (ct in usable) {
  t_ids <- names(t_types)[as.character(t_types) == ct]
  n_ids <- names(norm_types)[as.character(norm_types) == ct]
  t_ids <- intersect(t_ids, colnames(tumor_mat))
  n_ids <- intersect(n_ids, colnames(norm_mat))
  if (length(t_ids) < 20 || length(n_ids) < 10) next
  Tsub <- tumor_mat[, t_ids, drop = FALSE]
  Nsub <- norm_mat[, n_ids, drop = FALSE]
  colnames(Tsub) <- paste0("T_", seq_along(t_ids))
  colnames(Nsub) <- paste0("N_", seq_along(n_ids))
  delta <- rowMeans(Tsub, na.rm = TRUE) - rowMeans(Nsub, na.rm = TRUE)
  B <- cbind(Tsub, Nsub)
  group <- factor(c(rep("tumor", length(t_ids)), rep("normal", length(n_ids))),
                  levels = c("normal", "tumor"))
  fit <- eBayes(lmFit(B, model.matrix(~ group)))
  tt <- topTable(fit, coef = "grouptumor", number = Inf, sort.by = "none")
  if (!identical(rownames(tt), rownames(B))) tt <- tt[rownames(B), , drop = FALSE]
  is_dmr <- !is.na(tt$adj.P.Val) & tt$adj.P.Val < fdr & abs(delta) >= min_abs
  call_mat[, ct] <- is_dmr
  message(sprintf("  %s DMRs=%d", ct, sum(is_dmr, na.rm = TRUE)))
}
consensus <- rowSums(call_mat) >= 2
cond_probes <- probes[consensus]
remain <- intersect(cond_probes, raw)
anno <- read.delim(
  file.path(root, "data/ent_pancan33/external/HM450.hg38.manifest.gencode.v36.tsv"),
  stringsAsFactors = FALSE
)
sub <- anno[anno$probeID %in% remain, "genesUniq", drop = TRUE]
genes <- sort(unique(trimws(unlist(strsplit(paste(na.omit(sub), collapse = ";"), "[,;]")))))
genes <- genes[nzchar(genes)]
writeLines(remain, file.path(out_dir, "limma_conditioned_remaining_raw_probe_ids.txt"))
writeLines(genes, file.path(out_dir, "limma_conditioned_remaining_gene_symbols.txt"))
summary <- list(
  method = "limma_on_type_purity_residuals",
  n_raw = length(raw),
  n_conditioned_consensus = length(cond_probes),
  n_remain = length(remain),
  frac_buffer = 1 - length(remain) / max(length(raw), 1),
  n_remain_genes = length(genes)
)
writeLines(
  toJSON(summary, auto_unbox = TRUE, pretty = TRUE),
  file.path(out_dir, "tn_dmr_conditioned_limma_summary.json")
)
message("limma buffer=", summary$frac_buffer, " remain=", summary$n_remain)
