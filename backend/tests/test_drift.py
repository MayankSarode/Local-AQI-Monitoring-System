import numpy as np
import pytest

from app.ml.drift import calculate_psi, evaluate_rolling_error, run_ks_test


def test_psi_identical_distributions_is_near_zero():
    rng = np.random.default_rng(42)
    ref = rng.normal(loc=50.0, scale=10.0, size=1000)
    cur = rng.normal(loc=50.0, scale=10.0, size=1000)

    psi = calculate_psi(ref, cur)
    assert psi < 0.10


def test_psi_strongly_shifted_distribution_detects_drift():
    rng = np.random.default_rng(42)
    monsoon = rng.normal(loc=30.0, scale=8.0, size=500)
    winter = rng.normal(loc=150.0, scale=25.0, size=500)

    psi = calculate_psi(monsoon, winter)
    assert psi >= 0.25


def test_ks_test_distinguishes_same_vs_shifted():
    rng = np.random.default_rng(7)
    ref = rng.normal(loc=40.0, scale=12.0, size=400)
    same = rng.normal(loc=40.0, scale=12.0, size=400)
    shifted = rng.normal(loc=110.0, scale=12.0, size=400)

    same_res = run_ks_test(ref, same)
    shifted_res = run_ks_test(ref, shifted)

    assert same_res["p_value"] > 0.05
    assert shifted_res["p_value"] < 0.001
    assert shifted_res["statistic"] > 0.5


def test_rolling_error_flags_degradation():
    y_true = np.full(100, 100.0)
    baseline_mae = 20.0

    # Within normal range
    y_pred_ok = y_true + 15.0
    ok_res = evaluate_rolling_error(y_true, y_pred_ok, baseline_mae=baseline_mae)
    assert ok_res["status"] == "healthy"

    # +60% worse than baseline
    y_pred_bad = y_true + (baseline_mae * 1.6)
    bad_res = evaluate_rolling_error(y_true, y_pred_bad, baseline_mae=baseline_mae)
    assert bad_res["status"] == "drift"
    assert bad_res["error_ratio"] == pytest.approx(1.6, rel=1e-2)