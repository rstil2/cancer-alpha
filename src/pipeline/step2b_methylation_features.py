#!/usr/bin/env python3
"""Step 2b: Extract methylation features from real TCGA methylation beta files.

Writes:
  - methylation_features_wide.pkl — NA-filtered/imputed probe matrix (float16)
  - methylation_features.pkl      — legacy top-2000 by *global* variance (compat)

Prefer step4_leakage_free.py for train-only top-2000 selection from the wide matrix.

Memory-conscious: builds a float32 matrix directly (no per-sample Python dicts).
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MAPPING_CSV = PROJECT_ROOT / "data" / "file_patient_mapping.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "real_model_results"

TOP_N_PROBES = 2000  # Keep top N most variable CpG probes (legacy global)
MAX_NA_FRAC = 0.1  # Drop probes with >10% NA across samples
UNIVERSE_SAMPLE = 20  # Files used to define shared probe universe


def parse_methylation_betas_filtered(filepath, allowed_probes=None):
    """Parse SeSAMe level3betas.txt.

    If allowed_probes is a set, only those probes are returned.
    Values are float or np.nan.
    """
    probes = {}
    with open(filepath) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) != 2:
                continue
            probe_id, beta_str = parts
            if not probe_id.startswith("cg"):
                continue
            if allowed_probes is not None and probe_id not in allowed_probes:
                continue
            if beta_str == "NA" or beta_str == "":
                probes[probe_id] = np.nan
            else:
                try:
                    probes[probe_id] = float(beta_str)
                except ValueError:
                    probes[probe_id] = np.nan
    return probes


def main():
    print("=" * 60)
    print("Step 2b: Extracting methylation features from real TCGA data")
    print("=" * 60)

    if not MAPPING_CSV.exists():
        print(f"ERROR: {MAPPING_CSV} not found. Run step1 first.")
        sys.exit(1)

    mapping_df = pd.read_csv(MAPPING_CSV)
    meth_map = mapping_df[
        (mapping_df["data_type"] == "methylation")
        & (mapping_df["sample_type"] == "Primary Tumor")
        & (mapping_df["has_local_file"] == True)
    ].copy()

    meth_map = meth_map.drop_duplicates(subset=["case_submitter_id", "project_id"], keep="first")
    print(f"\nPrimary Tumor methylation files: {len(meth_map)}")
    for ct in sorted(meth_map["project_id"].unique()):
        n = len(meth_map[meth_map["project_id"] == ct])
        print(f"  {ct}: {n}")

    print(f"\nPass 1: Determining probe universe from first {UNIVERSE_SAMPLE} files...")
    probe_universe = None
    for idx, (_, row) in enumerate(meth_map.head(UNIVERSE_SAMPLE).iterrows()):
        probes = parse_methylation_betas_filtered(row["local_path"], allowed_probes=None)
        keys = set(probes.keys())
        if probe_universe is None:
            probe_universe = keys
        else:
            probe_universe &= keys
        print(f"  After file {idx+1}: {len(probe_universe)} shared probes")
    probe_list = sorted(probe_universe)
    probe_to_idx = {p: i for i, p in enumerate(probe_list)}
    allowed = set(probe_list)
    print(f"  Probe universe size: {len(probe_list)}")

    n_samples = len(meth_map)
    n_probes = len(probe_list)
    print(f"\nPass 2: Parsing {n_samples} files into float32 matrix "
          f"({n_samples}×{n_probes} ≈ {n_samples * n_probes * 4 / 1e9:.1f} GB)...")

    meth_matrix = np.full((n_samples, n_probes), np.nan, dtype=np.float32)
    patient_ids = []
    cancer_types = []
    valid_row = 0

    for idx, (_, row) in enumerate(meth_map.iterrows()):
        probes = parse_methylation_betas_filtered(row["local_path"], allowed_probes=allowed)
        if not probes:
            continue
        patient_ids.append(row["case_submitter_id"])
        cancer_types.append(row["project_id"])
        for probe_id, val in probes.items():
            meth_matrix[valid_row, probe_to_idx[probe_id]] = val
        valid_row += 1
        if (idx + 1) % 50 == 0:
            print(f"  Parsed {idx+1}/{n_samples} files (kept {valid_row})...")

    meth_matrix = meth_matrix[:valid_row]
    print(f"  Successfully parsed {valid_row} samples")

    print("\nFiltering probes by NA rate...")
    valid_counts = np.sum(~np.isnan(meth_matrix), axis=0)
    min_valid = int((1 - MAX_NA_FRAC) * valid_row)
    keep_mask = valid_counts >= min_valid
    kept_idx = np.where(keep_mask)[0]
    kept_probes = [probe_list[i] for i in kept_idx]
    meth_matrix = meth_matrix[:, kept_idx]
    print(f"  Probes with <{MAX_NA_FRAC*100:.0f}% NA: {len(kept_probes)} "
          f"(from {n_probes})")

    print("Imputing remaining NAs with probe medians...")
    na_count = int(np.isnan(meth_matrix).sum())
    for j in range(meth_matrix.shape[1]):
        col = meth_matrix[:, j]
        mask = np.isnan(col)
        if mask.any():
            meth_matrix[mask, j] = np.nanmedian(col)
    print(f"  Imputed {na_count} NA values ({na_count / meth_matrix.size * 100:.2f}%)")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Wide matrix for leakage-free selection (float16 to limit disk/RAM)
    print("Writing wide float16 matrix...")
    meth_wide = pd.DataFrame(
        meth_matrix.astype(np.float16),
        columns=kept_probes,
        index=patient_ids,
    )
    meth_wide.to_pickle(OUTPUT_DIR / "methylation_features_wide.pkl")
    pd.Series(kept_probes).to_csv(
        OUTPUT_DIR / "methylation_probe_names_wide.csv", index=False, header=False
    )
    print(f"  Saved methylation_features_wide.pkl: {meth_wide.shape}")
    del meth_wide  # free before legacy filter

    # Legacy global variance filter
    print(f"Applying legacy global variance filter (top {TOP_N_PROBES})...")
    variances = np.var(meth_matrix, axis=0)
    top_indices = np.argsort(variances)[-TOP_N_PROBES:]
    top_indices = np.sort(top_indices)
    meth_filtered = meth_matrix[:, top_indices]
    top_probe_names = [kept_probes[i] for i in top_indices]

    metadata = pd.DataFrame({"patient_id": patient_ids, "cancer_type": cancer_types})
    meth_df = pd.DataFrame(meth_filtered, columns=top_probe_names, index=patient_ids)
    meth_df.to_pickle(OUTPUT_DIR / "methylation_features.pkl")
    metadata.to_csv(OUTPUT_DIR / "methylation_metadata.csv", index=False)
    pd.Series(top_probe_names).to_csv(
        OUTPUT_DIR / "methylation_probe_names.csv", index=False, header=False
    )

    print(f"\nSaved to {OUTPUT_DIR}:")
    print(f"  methylation_features_wide.pkl: ({valid_row}, {len(kept_probes)})")
    print(f"  methylation_features.pkl (legacy): {meth_filtered.shape}")
    print("\nDone!")


if __name__ == "__main__":
    main()
