#!/usr/bin/env python3
"""Phase 1 lineage / tissue upper-bound engine (E-NT).

Estimand: nested outer balanced accuracy predicting cancer type (tissue proxy)
from methylation probes under Tier A-strict partition-confined FS + scaling.

Optional modalities:
  --modality meth          methylation only (primary lineage estimand)
  --modality expr          expression only
  --modality meth+expr     both (no mutations; maximizes matched n)

Usage:
  python src/pipeline_ent/phase1_lineage_baseline.py --smoke
  python src/pipeline_ent/phase1_lineage_baseline.py --modality meth
  python src/pipeline_ent/phase1_lineage_baseline.py --modality meth --cohort all_matched
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src" / "pipeline"))

from modality_cv import run_nested, run_shuffled_control  # noqa: E402
from nested_cv_utils import (  # noqa: E402
    RANDOM_STATE,
    SAMPLES_PER_CLASS,
    TOP_N,
    build_balanced_ids,
)

SRC = ROOT / "data" / "real_model_results"
OUT_ROOT = ROOT / "science" / "epigenetic_buffer" / "phase1"


def load_labels(meta_path: Path) -> pd.Series:
    meta = pd.read_csv(meta_path)
    return pd.Series(
        meta["cancer_type"].astype(str).values,
        index=meta["patient_id"].astype(str).values,
        name="cancer_type",
    )


def parse_args():
    p = argparse.ArgumentParser(description="E-NT Phase 1 lineage baseline")
    p.add_argument("--smoke", action="store_true")
    p.add_argument(
        "--data-dir",
        type=Path,
        default=SRC,
        help="Feature directory (default Study 2; use data/ent_pancan33 for pan-cancer)",
    )
    p.add_argument(
        "--out-name",
        type=str,
        default=None,
        help="Optional output folder name under phase1/",
    )
    p.add_argument(
        "--modality",
        choices=["meth", "expr", "meth+expr"],
        default="meth",
        help="Feature modalities for lineage/tissue prediction",
    )
    p.add_argument(
        "--cohort",
        choices=["balanced", "all_matched"],
        default="balanced",
        help="balanced: Study 2-style per-class subsample; all_matched: all labeled overlaps",
    )
    p.add_argument("--samples-per-class", type=int, default=SAMPLES_PER_CLASS)
    p.add_argument("--outer-folds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--inner-folds", type=int, default=3)
    p.add_argument("--top-n", type=int, default=TOP_N)
    p.add_argument("--skip-shuffle", action="store_true")
    p.add_argument("--seeds", type=str, default="42,43,44")
    return p.parse_args()


def main():
    args = parse_args()
    data_dir = args.data_dir
    run_tag = args.out_name or f"lineage_{args.modality.replace('+', '_')}_{args.cohort}"
    if "ent_pancan33" in str(data_dir):
        run_tag = args.out_name or f"pancan33_{args.modality.replace('+', '_')}_{args.cohort}"
    out = OUT_ROOT / run_tag
    out.mkdir(parents=True, exist_ok=True)

    required = [
        data_dir / "expression_metadata.csv",
        data_dir / "methylation_features_wide.pkl",
        data_dir / "expression_features_wide.pkl",
    ]
    for req in required:
        if not req.exists():
            raise FileNotFoundError(f"Missing {req}")

    print("Loading matrices...")
    print(f"Data dir: {data_dir}")
    labels_all = load_labels(data_dir / "expression_metadata.csv")
    meth = pd.read_pickle(data_dir / "methylation_features_wide.pkl")
    expr = pd.read_pickle(data_dir / "expression_features_wide.pkl")
    meth.index = meth.index.astype(str)
    expr.index = expr.index.astype(str)

    if args.modality == "meth":
        common = sorted(set(meth.index) & set(labels_all.index))
        modality_frames = [("meth_", meth.loc[common])]
    elif args.modality == "expr":
        common = sorted(set(expr.index) & set(labels_all.index))
        modality_frames = [("expr_", expr.loc[common])]
    else:
        common = sorted(set(meth.index) & set(expr.index) & set(labels_all.index))
        modality_frames = [("meth_", meth.loc[common]), ("expr_", expr.loc[common])]

    labels = labels_all.loc[common]
    if args.cohort == "balanced":
        balanced_ids = build_balanced_ids(labels, args.samples_per_class, RANDOM_STATE)
    else:
        balanced_ids = list(labels.index.astype(str))

    y_series = labels.loc[balanced_ids]
    with open(out / "patient_ids.json", "w") as f:
        json.dump(
            {
                "patient_ids": balanced_ids,
                "cohort": args.cohort,
                "modality": args.modality,
                "seed": RANDOM_STATE,
                "n_per_class": args.samples_per_class if args.cohort == "balanced" else None,
                "class_counts": y_series.value_counts().to_dict(),
            },
            f,
            indent=2,
        )

    if args.smoke:
        outer_folds, repeats, inner_folds = 2, 1, 2
        model_names = ["LogisticRegression", "RandomForest"]
        seeds = [42]
        print("SMOKE mode: 2 outer × 1 repeat × 2 models × 2 inner")
    else:
        outer_folds = args.outer_folds
        repeats = args.repeats
        inner_folds = args.inner_folds
        model_names = ["LightGBM", "XGBoost", "RandomForest", "LogisticRegression"]
        seeds = [int(x) for x in args.seeds.split(",")][:repeats]
        print(
            f"Full nested CV: {outer_folds} outer × {repeats} repeats × "
            f"{inner_folds} inner × {len(model_names)} models"
        )

    print(
        f"Lineage estimand: {args.modality} → cancer_type | "
        f"n={len(balanced_ids)} | classes={y_series.nunique()} | top_n={args.top_n}"
    )

    t0 = time.time()
    nested = run_nested(
        modality_frames,
        y_series,
        balanced_ids,
        outer_folds,
        repeats,
        inner_folds,
        model_names,
        seeds,
        top_n=args.top_n,
    )

    shuffle = None
    if not args.skip_shuffle:
        print("Running shuffled-label nested control...")
        shuffle = run_shuffled_control(
            modality_frames,
            y_series,
            balanced_ids,
            outer_folds=min(outer_folds, 2 if args.smoke else outer_folds),
            seed=RANDOM_STATE,
            model_names=model_names,
            inner_folds=inner_folds,
            top_n=args.top_n,
        )
        print(
            f"  Shuffled outer BA: {shuffle['outer_ba_mean']:.4f} "
            f"(chance {shuffle['expected_chance']:.4f})"
        )

    elapsed = time.time() - t0
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "project": "epigenetic_buffer_hypothesis",
        "phase": 1,
        "estimand": "tissue_lineage_upper_bound_nested_cv",
        "protocol": "nested_cv_tier_a_strict_train_only_fs_scale_model_selection",
        "modality": args.modality,
        "cohort": args.cohort,
        "label": "cancer_type_tissue_proxy",
        "n_patients": len(balanced_ids),
        "n_classes": int(y_series.nunique()),
        "outer_folds": outer_folds,
        "repeats": repeats,
        "inner_folds": inner_folds,
        "top_n_per_modality": args.top_n,
        "models": model_names,
        "seeds": seeds,
        "elapsed_seconds": elapsed,
        "smoke": bool(args.smoke),
        "claim_note": (
            "This is a lineage/tissue prediction upper bound under leakage-free nested CV. "
            "It is not a neutrality fraction (>90%/<10%) estimate."
        ),
        **nested["summary"],
        "shuffled_label_control": shuffle,
    }

    slim_folds = []
    for r in nested["fold_results"]:
        slim_folds.append(
            {
                "repeat": r["repeat"],
                "fold": r["fold"],
                "seed": r["seed"],
                "champion": r["champion"],
                "test_balanced_accuracy": r["test_balanced_accuracy"],
                "inner_table": r["inner_table"],
                "n_features": r["n_features"],
                "seconds": r["seconds"],
                "confusion_matrix": r["confusion_matrix"],
                "feature_set_sizes": {k: len(v) for k, v in r["feature_sets"].items()},
            }
        )

    with open(out / "nested_cv_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(out / "outer_fold_results.json", "w") as f:
        json.dump(slim_folds, f, indent=2)
    with open(out / "predictions_outer.json", "w") as f:
        json.dump(nested["oof_preds"], f, indent=2)
    if shuffle:
        with open(out / "shuffled_label_nested.json", "w") as f:
            json.dump(shuffle, f, indent=2)

    with open(out / "selected_features_fold0.json", "w") as f:
        json.dump(nested["fold_results"][0]["feature_sets"], f, indent=2)

    md = [
        "# E-NT Phase 1 — lineage / tissue upper bound",
        "",
        f"Modality: **{args.modality}** | Cohort: **{args.cohort}** | n={len(balanced_ids)}",
        "",
        f"Outer BA: **{summary['outer_ba_mean'] * 100:.2f}% ± {summary['outer_ba_std'] * 100:.2f}%** "
        f"(95% CI {summary['outer_ba_ci95'][0] * 100:.2f}–{summary['outer_ba_ci95'][1] * 100:.2f}%)",
        "",
        "Protocol: Tier A-strict nested CV (train-only top-N variance FS + StandardScaler).",
        f"Champion counts: {summary['champion_counts']}",
        f"Feature stability: {summary['feature_stability']}",
        "",
        "> Not a neutrality-fraction result. See CLAIM_BOUNDARIES.md.",
        "",
        "| Repeat | Fold | Champion | Test BA |",
        "|-------:|-----:|----------|--------:|",
    ]
    for r in slim_folds:
        md.append(
            f"| {r['repeat']} | {r['fold']} | {r['champion']} | {r['test_balanced_accuracy']:.4f} |"
        )
    if shuffle:
        md += [
            "",
            f"Shuffled-label nested BA: {shuffle['outer_ba_mean']:.4f} "
            f"(chance {shuffle['expected_chance']:.4f})",
        ]
    (out / "LINEAGE_BASELINE.md").write_text("\n".join(md) + "\n")

    print("Wrote", out)
    print(
        f"Nested outer BA: {summary['outer_ba_mean']:.4f} ± {summary['outer_ba_std']:.4f} "
        f"({elapsed / 60:.1f} min)"
    )


if __name__ == "__main__":
    main()
