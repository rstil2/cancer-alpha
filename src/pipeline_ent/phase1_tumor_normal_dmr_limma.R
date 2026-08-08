#!/usr/bin/env Rscript
# Tumor–normal limma DMR screen (M-values) for E-NT Phase 3 parity.
# Run from repo root:
#   Rscript src/pipeline_ent/phase1_tumor_normal_dmr_limma.R

suppressPackageStartupMessages({
  library(limma)
  library(reticulate)
})

args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(flag, default) {
  i <- match(flag, args)
  if (!is.na(i) && i < length(args)) return(args[[i + 1]])
  default
}
min_normals <- as.integer(get_arg("--min-normals", "10"))
min_tumors <- as.integer(get_arg("--min-tumors", "20"))
fdr <- as.numeric(get_arg("--fdr", "0.05"))
min_abs_delta <- as.numeric(get_arg("--min-abs-delta", "0.2"))
min_types <- as.integer(get_arg("--min-types", "2"))

root <- normalizePath(getwd())
stopifnot(file.exists(file.path(root, "data/ent_pancan33/methylation_features_wide.pkl")))
out_dir <- file.path(root, "science/epigenetic_buffer/phase1/tn_dmr_limma")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

use_python("/Users/stillwell/miniconda3/envs/cancer-alpha/bin/python", required = TRUE)

message("Loading matrices via reticulate...")
py_run_string(paste0("
import pickle, pandas as pd
from pathlib import Path
ROOT = Path(r'", root, "')
tumor = pickle.load(open(ROOT/'data/ent_pancan33/methylation_features_wide.pkl','rb'))
meta = pd.read_csv(ROOT/'data/ent_pancan33/methylation_metadata.csv')
meta['patient_id'] = meta['patient_id'].astype(str)
tumor.index = tumor.index.astype(str)
meta = meta.drop_duplicates('patient_id').set_index('patient_id')
shared = tumor.index.intersection(meta.index)
tumor = tumor.loc[shared]
meta = meta.loc[shared]
normals = pickle.load(open(ROOT/'science/epigenetic_buffer/phase1/tn_dmr/normal_methylation_features.pkl','rb'))
nmeta = pd.read_csv(ROOT/'science/epigenetic_buffer/phase1/tn_dmr/normal_methylation_metadata.csv')
normals.index = nmeta['patient_id'].astype(str).values
probes = [c for c in tumor.columns if str(c).startswith('cg')]
tumor = tumor[probes]
normals = normals.reindex(columns=probes)
tumor_types = meta['cancer_type'].astype(str)
norm_types = pd.Series(nmeta['cancer_type'].astype(str).values, index=nmeta['patient_id'].astype(str))
"))

probes <- py_to_r(py$probes)
tumor_py <- py$tumor
normals_py <- py$normals
tumor_types <- py_to_r(py$tumor_types)
norm_types <- py_to_r(py$norm_types)

# reticulate pandas → data.frame (samples × probes)
tumor_df <- py_to_r(tumor_py)
normals_df <- py_to_r(normals_py)
tumor_mat <- t(as.matrix(tumor_df))
norm_mat <- t(as.matrix(normals_df))
storage.mode(tumor_mat) <- "double"
storage.mode(norm_mat) <- "double"
colnames(tumor_mat) <- rownames(tumor_df)
colnames(norm_mat) <- rownames(normals_df)
rownames(tumor_mat) <- probes
rownames(norm_mat) <- probes

if (is.null(names(tumor_types))) {
  names(tumor_types) <- colnames(tumor_mat)
}
if (is.null(names(norm_types))) {
  names(norm_types) <- colnames(norm_mat)
}

beta_to_m <- function(b) {
  b <- pmin(pmax(b, 1e-4), 1 - 1e-4)
  log2(b / (1 - b))
}

type_tab <- table(as.character(norm_types))
usable <- names(type_tab)[as.integer(type_tab) >= min_normals]
usable <- usable[vapply(usable, function(ct) sum(as.character(tumor_types) == ct) >= min_tumors, logical(1))]
message("Usable types: ", length(usable))

call_mat <- matrix(FALSE, nrow = length(probes), ncol = length(usable))
rownames(call_mat) <- probes
colnames(call_mat) <- usable
delta_mat <- matrix(NA_real_, nrow = length(probes), ncol = length(usable))
rownames(delta_mat) <- probes
colnames(delta_mat) <- usable
per_type <- list()

for (ct in usable) {
  t_ids <- names(tumor_types)[as.character(tumor_types) == ct]
  n_ids <- names(norm_types)[as.character(norm_types) == ct]
  t_ids <- intersect(t_ids, colnames(tumor_mat))
  n_ids <- intersect(n_ids, colnames(norm_mat))
  if (length(t_ids) < min_tumors || length(n_ids) < min_normals) next

  # Patient IDs overlap between tumor and matched STN; unique colnames required
  # so delta and limma column selection never mix tumor/normal betas.
  Tsub <- tumor_mat[, t_ids, drop = FALSE]
  Nsub <- norm_mat[, n_ids, drop = FALSE]
  colnames(Tsub) <- paste0("T_", seq_along(t_ids))
  colnames(Nsub) <- paste0("N_", seq_along(n_ids))
  delta_beta <- rowMeans(Tsub, na.rm = TRUE) - rowMeans(Nsub, na.rm = TRUE)
  B <- cbind(Tsub, Nsub)
  M <- beta_to_m(B)
  group <- factor(c(rep("tumor", length(t_ids)), rep("normal", length(n_ids))),
                  levels = c("normal", "tumor"))
  design <- model.matrix(~ group)
  fit <- eBayes(lmFit(M, design))
  tt <- topTable(fit, coef = "grouptumor", number = Inf, sort.by = "none")
  # Align by probe order from M (sort.by=none); avoid name-join bugs
  if (!identical(rownames(tt), rownames(M))) {
    tt <- tt[rownames(M), , drop = FALSE]
  }
  is_dmr <- !is.na(tt$adj.P.Val) & tt$adj.P.Val < fdr & abs(delta_beta) >= min_abs_delta
  call_mat[, ct] <- is_dmr
  delta_mat[, ct] <- delta_beta
  n_dmr <- sum(is_dmr, na.rm = TRUE)
  per_type[[length(per_type) + 1]] <- data.frame(
    cancer_type = ct,
    n_tumor = length(t_ids),
    n_normal = length(n_ids),
    n_dmr = as.integer(n_dmr),
    frac_dmr = n_dmr / length(probes),
    stringsAsFactors = FALSE
  )
  message(sprintf("  %s: T=%d N=%d DMRs=%d (%.1f%%)", ct, length(t_ids), length(n_ids),
                  n_dmr, 100 * n_dmr / length(probes)))
}

per_type_df <- do.call(rbind, per_type)
write.csv(per_type_df, file.path(out_dir, "per_type_limma_dmr_summary.csv"), row.names = FALSE)

n_types_hit <- rowSums(call_mat)
consensus <- n_types_hit >= min_types
dmr_probes <- probes[consensus]
probe_table <- data.frame(
  probe = probes,
  n_types_dmr = as.integer(n_types_hit),
  is_consensus_dmr = consensus,
  mean_abs_delta_across_types = rowMeans(abs(delta_mat), na.rm = TRUE),
  stringsAsFactors = FALSE
)
write.csv(probe_table, file.path(out_dir, "probe_tn_limma_dmr_calls.csv"), row.names = FALSE)
write.csv(call_mat, file.path(out_dir, "probe_by_type_limma_dmr_calls.csv"))

anno <- read.delim(file.path(root, "data/ent_pancan33/external/HM450.hg38.manifest.gencode.v36.tsv"),
                   stringsAsFactors = FALSE)
sub <- anno[anno$probeID %in% dmr_probes, c("probeID", "genesUniq"), drop = FALSE]
genes <- unique(unlist(strsplit(paste(na.omit(sub$genesUniq), collapse = ";"), "[,;]")))
genes <- sort(unique(trimws(genes)))
genes <- genes[nzchar(genes)]
writeLines(dmr_probes, file.path(out_dir, "tn_limma_dmr_probe_ids.txt"))
writeLines(genes, file.path(out_dir, "tn_limma_dmr_gene_symbols.txt"))

summary <- list(
  method = "limma_ebayes_Mvalues",
  not_welch = TRUE,
  thresholds = list(
    min_normals = min_normals,
    min_tumors = min_tumors,
    fdr = fdr,
    min_abs_delta_beta = min_abs_delta,
    min_types_for_consensus = min_types
  ),
  n_probes_tested = length(probes),
  n_usable_types = length(usable),
  n_consensus_dmr_probes = length(dmr_probes),
  n_dmr_genes = length(genes)
)
writeLines(jsonlite::toJSON(summary, auto_unbox = TRUE, pretty = TRUE),
           file.path(out_dir, "tn_limma_dmr_summary.json"))

md <- c(
  "# Tumor–normal limma DMR screen",
  "",
  "- Method: **limma lmFit + eBayes on M-values**; BH adj.P; |Δβ|≥ threshold on beta scale",
  sprintf("- Types: **%d** | consensus (≥%d types): **%d** probes → **%d** genes",
          length(usable), min_types, length(dmr_probes), length(genes)),
  "",
  "## Per-type",
  "",
  paste(capture.output(print(per_type_df, row.names = FALSE)), collapse = "\n"),
  ""
)
writeLines(md, file.path(out_dir, "TN_DMR_LIMMA.md"))
message("Wrote ", out_dir)
message("consensus_probes=", length(dmr_probes), " genes=", length(genes))
