#!/usr/bin/env python3
"""Isolation and determinism tests for Study 2 nested CV helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src" / "pipeline"))

from nested_cv_utils import (  # noqa: E402
    assemble_matrix,
    fit_scaler_transform,
    jaccard,
    select_top_variance,
)


def test_select_top_variance_ignores_test_rows():
    rng = np.random.RandomState(0)
    # 10 patients × 5 features; make feature F_test unique high variance on test only
    idx = [f"P{i}" for i in range(10)]
    data = rng.normal(0, 0.1, size=(10, 5))
    cols = ["A", "B", "C", "D", "F_test"]
    # Train rows 0-6: F_test nearly constant
    data[:7, 4] = 1.0
    # Test rows 7-9: F_test huge variance
    data[7:, 4] = [0.0, 50.0, -50.0]
    df = pd.DataFrame(data, index=idx, columns=cols)
    train_ids = idx[:7]
    selected = select_top_variance(df, train_ids, top_n=2)
    assert "F_test" not in selected, selected


def test_scaler_matches_train_mean():
    idx = [f"P{i}" for i in range(8)]
    X = pd.DataFrame(np.arange(32, dtype=float).reshape(8, 4), index=idx, columns=list("ABCD"))
    train = idx[:5]
    test = idx[5:]
    X_tr, X_te, scaler = fit_scaler_transform(X.loc[train], X.loc[test])
    assert np.allclose(scaler.mean_, X.loc[train].values.mean(axis=0))
    assert not np.allclose(scaler.mean_, X.values.mean(axis=0))
    assert X_tr.shape == (5, 4)
    assert X_te.shape == (3, 4)


def test_assemble_prefixes_and_shapes():
    expr = pd.DataFrame(np.ones((4, 3)), index=["a", "b", "c", "d"], columns=["g1", "g2", "g3"])
    meth = pd.DataFrame(np.ones((4, 2)), index=["a", "b", "c", "d"], columns=["p1", "p2"])
    mut = pd.DataFrame(np.ones((4, 1)), index=["a", "b", "c", "d"], columns=["m1"])
    X = assemble_matrix(expr, meth, mut, ["a", "b"], ["g1", "g2"], ["p1"])
    assert X.shape == (2, 4)
    assert list(X.columns) == ["g1", "g2", "mut_m1", "meth_p1"]


def test_jaccard():
    assert jaccard(["a", "b"], ["b", "c"]) == 1 / 3
    assert jaccard([], []) == 1.0


def main():
    test_select_top_variance_ignores_test_rows()
    test_scaler_matches_train_mean()
    test_assemble_prefixes_and_shapes()
    test_jaccard()
    print("All nested_cv isolation tests passed.")


if __name__ == "__main__":
    main()
