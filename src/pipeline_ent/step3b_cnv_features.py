#!/usr/bin/env python3
"""Step 3b: Extract summary CNV features from GATK4 segment files.

Produces patient-level burden summaries (not gene-level calls) suitable as
E-NT somatic-load covariates alongside TMB:
  n_segments, frac_amp, frac_del, mean_abs_segment_mean, amp_burden, del_burden

Pan-cancer E-NT builds should use --output-dir data/ent_pancan33.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "pipeline_ent"))
from pancan_config import TUMOR_SAMPLE_TYPES  # noqa: E402

MAPPING_CSV = PROJECT_ROOT / "data" / "file_patient_mapping.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "ent_pancan33"

AMP_THR = 0.2
DEL_THR = -0.2


def summarize_seg(filepath: str) -> dict[str, float] | None:
    try:
        df = pd.read_csv(filepath, sep="\t")
    except Exception as e:
        print(f"  Warning: could not read {filepath}: {e}")
        return None
    if df.empty or "Segment_Mean" not in df.columns:
        return None

    means = df["Segment_Mean"].astype(float).values
    lengths = (df["End"].astype(float) - df["Start"].astype(float)).clip(lower=1.0).values
    total_len = float(lengths.sum())
    amp = means > AMP_THR
    deletion = means < DEL_THR
    return {
        "cnv_n_segments": float(len(means)),
        "cnv_frac_amp": float(amp.mean()),
        "cnv_frac_del": float(deletion.mean()),
        "cnv_mean_abs_segment_mean": float(np.mean(np.abs(means))),
        "cnv_amp_burden": float((lengths[amp] * means[amp]).sum() / total_len) if amp.any() else 0.0,
        "cnv_del_burden": float((lengths[deletion] * np.abs(means[deletion])).sum() / total_len)
        if deletion.any()
        else 0.0,
        "cnv_length_weighted_mean": float((lengths * means).sum() / total_len),
    }


def parse_args():
    p = argparse.ArgumentParser(description="Extract TCGA CNV summary features")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--mapping-csv", type=Path, default=MAPPING_CSV)
    return p.parse_args()


def main():
    args = parse_args()
    output_dir = args.output_dir
    mapping_csv = args.mapping_csv

    print("=" * 60)
    print("Step 3b: Extracting CNV summary features")
    print(f"Output: {output_dir}")
    print("=" * 60)

    if not mapping_csv.exists():
        print(f"ERROR: {mapping_csv} not found. Run step1 first.")
        sys.exit(1)

    mapping_df = pd.read_csv(mapping_csv)
    cnv_map = mapping_df[
        (mapping_df["data_type"] == "copy_number")
        & (mapping_df["sample_type"].isin(TUMOR_SAMPLE_TYPES))
        & (mapping_df["has_local_file"] == True)
    ].copy()
    cnv_map = cnv_map.drop_duplicates(subset=["case_submitter_id", "project_id"], keep="first")
    print(f"\nTumor CNV files: {len(cnv_map)}")

    all_features = {}
    for idx, (_, row) in enumerate(cnv_map.iterrows()):
        feats = summarize_seg(row["local_path"])
        if feats is None:
            continue
        all_features[row["case_submitter_id"]] = {
            "cancer_type": row["project_id"],
            "features": feats,
        }
        if (idx + 1) % 100 == 0:
            print(f"  Parsed {idx+1}/{len(cnv_map)} files...", flush=True)

    print(f"  Successfully parsed {len(all_features)} samples")
    if not all_features:
        print("ERROR: no CNV features extracted")
        sys.exit(1)

    patient_ids = sorted(all_features.keys())
    feature_names = sorted(all_features[patient_ids[0]]["features"].keys())
    mat = np.zeros((len(patient_ids), len(feature_names)), dtype=np.float32)
    for i, pid in enumerate(patient_ids):
        for j, fname in enumerate(feature_names):
            mat[i, j] = all_features[pid]["features"][fname]

    metadata = pd.DataFrame(
        {
            "patient_id": patient_ids,
            "cancer_type": [all_features[pid]["cancer_type"] for pid in patient_ids],
        }
    )
    os.makedirs(output_dir, exist_ok=True)
    pd.DataFrame(mat, columns=feature_names, index=patient_ids).to_pickle(
        output_dir / "cnv_features.pkl"
    )
    metadata.to_csv(output_dir / "cnv_metadata.csv", index=False)
    print(f"\nSaved {output_dir / 'cnv_features.pkl'}: {mat.shape}")
    print("Done!")


if __name__ == "__main__":
    main()
