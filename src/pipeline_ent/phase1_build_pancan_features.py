#!/usr/bin/env python3
"""Orchestrate E-NT pan-cancer feature rebuild into data/ent_pancan33/.

Runs step2 → step2b → step3 → step3b → matched manifest.
Does not touch data/real_model_results/ (Study 2).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = Path(sys.executable)
OUT = ROOT / "data" / "ent_pancan33"
LOG = ROOT / "science" / "epigenetic_buffer" / "phase1" / "pancan_feature_build.log"


def run(cmd: list[str]) -> None:
    print("\n>>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--skip-expression", action="store_true")
    p.add_argument("--skip-methylation", action="store_true")
    p.add_argument("--skip-mutation", action="store_true")
    p.add_argument("--skip-cnv", action="store_true")
    p.add_argument("--skip-manifest", action="store_true")
    args = p.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    out = str(OUT)

    steps = []
    if not args.skip_expression:
        steps.append(
            [
                str(PY),
                "src/pipeline/step2_expression_features.py",
                "--output-dir",
                out,
            ]
        )
    if not args.skip_methylation:
        steps.append(
            [
                str(PY),
                "src/pipeline/step2b_methylation_features.py",
                "--output-dir",
                out,
            ]
        )
    if not args.skip_mutation:
        steps.append(
            [
                str(PY),
                "src/pipeline/step3_mutation_features.py",
                "--output-dir",
                out,
            ]
        )
    if not args.skip_cnv:
        steps.append(
            [
                str(PY),
                "src/pipeline_ent/step3b_cnv_features.py",
                "--output-dir",
                out,
            ]
        )
    if not args.skip_manifest:
        steps.append([str(PY), "src/pipeline_ent/phase1_matched_manifest.py"])

    for cmd in steps:
        run(cmd)

    print(f"\nPan-cancer feature build complete → {OUT}")


if __name__ == "__main__":
    main()
