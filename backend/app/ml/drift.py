import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from app.ml.quality import run_quality_report

DRIFT_FEATURES: tuple[str, ...] = (
    "pm25",
    "temperature_c",
    "relative_humidity",
    "wind_speed_kmh",
    "precipitation_mm",
)

PSI_WARNING = 0.10
PSI_DRIFT = 0.25
KS_ALPHA = 0.05
ERROR_RATIO_WARNING = 1.25
ERROR_RATIO_DRIFT = 1.50
MIN_DRIFT_SAMPLES = 24


def _clean_finite(values) -> np.ndarray:
    arr = np.asarray(values, dtype=float).ravel()
    return arr[np.isfinite(arr)]


def calculate_psi(
    expected,
    actual,
    bins: int = 10,
    eps: float = 1e-4,
) -> float:
    """Population Stability Index comparing reference (expected) vs. current (actual)."""
    exp = _clean_finite(expected)
    act = _clean_finite(actual)
    if exp.size == 0 or act.size == 0:
        raise ValueError("PSI inputs must contain at least one finite value each.")

    # Handle constant reference series (e.g., all-zero dry-season precipitation)
    if exp.min() == exp.max():
        c = exp[0]
        exp_counts = np.array([0.0, float(exp.size), 0.0])
        act_counts = np.array(
            [
                float(np.sum(act < c)),
                float(np.sum(act == c)),
                float(np.sum(act > c)),
            ]
        )
    else:
        quantiles = np.quantile(exp, np.linspace(0.0, 1.0, bins + 1))
        interior = np.unique(quantiles[1:-1])
        if interior.size == 0:
            interior = np.array([0.5 * (exp.min() + exp.max())])

        n_bins = interior.size + 1
        # right=True creates (-inf, e0], (e0, e1], ..., (e_{k-1}, +inf) so 0.0 stays isolated
        exp_idx = np.digitize(exp, interior, right=True)
        act_idx = np.digitize(act, interior, right=True)
        exp_counts = np.bincount(exp_idx, minlength=n_bins).astype(float)
        act_counts = np.bincount(act_idx, minlength=n_bins).astype(float)

    exp_pct = np.clip(exp_counts / exp_counts.sum(), eps, None)
    act_pct = np.clip(act_counts / act_counts.sum(), eps, None)
    exp_pct /= exp_pct.sum()
    act_pct /= act_pct.sum()

    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def classify_psi(psi_value: float) -> str:
    if psi_value >= PSI_DRIFT:
        return "drift"
    if psi_value >= PSI_WARNING:
        return "warning"
    return "healthy"


def run_ks_test(expected, actual, alpha: float = KS_ALPHA) -> dict:
    """Two-sample Kolmogorov-Smirnov test comparing reference vs. current ECDFs."""
    exp = _clean_finite(expected)
    act = _clean_finite(actual)
    if exp.size == 0 or act.size == 0:
        raise ValueError("KS inputs must contain at least one finite value each.")

    res = ks_2samp(exp, act)
    p_val = float(res.pvalue)
    return {
        "statistic": round(float(res.statistic), 4),
        "p_value": p_val,
        "drifted": bool(p_val < alpha),
        "n_ref": int(exp.size),
        "n_cur": int(act.size),
    }


def evaluate_rolling_error(
    y_true,
    y_pred,
    baseline_mae: float,
    window_hours: int = 168,
    min_samples: int = 24,
) -> dict:
    """Compare recent logged predictions against arriving ground-truth actuals."""
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    if yt.shape != yp.shape:
        raise ValueError("y_true and y_pred must have the same shape.")

    valid = np.isfinite(yt) & np.isfinite(yp)
    yt = yt[valid][-window_hours:]
    yp = yp[valid][-window_hours:]

    if yt.size < min_samples:
        return {
            "status": "insufficient_data",
            "n_matched": int(yt.size),
            "rolling_mae": None,
            "baseline_mae": round(float(baseline_mae), 2),
            "error_ratio": None,
        }

    rolling_mae = float(np.mean(np.abs(yt - yp)))
    ratio = rolling_mae / baseline_mae if baseline_mae > 1e-9 else float("inf")
    if ratio >= ERROR_RATIO_DRIFT:
        status = "drift"
    elif ratio >= ERROR_RATIO_WARNING:
        status = "warning"
    else:
        status = "healthy"

    return {
        "status": status,
        "n_matched": int(yt.size),
        "rolling_mae": round(rolling_mae, 2),
        "baseline_mae": round(float(baseline_mae), 2),
        "error_ratio": round(ratio, 3) if np.isfinite(ratio) else None,
    }


def check_station_drift(
    station_id: int,
    raw_df: pd.DataFrame,
    reference_data: dict[str, np.ndarray],
    baseline_mae: float,
    recent_days: int = 14,
    matched_logs_df: pd.DataFrame | None = None,
) -> dict:
    """Run distribution drift (PSI + KS), rolling error, and recent sensor-health checks."""
    obs_idx = raw_df["pm25"].dropna().index
    if obs_idx.empty:
        return {"station_id": station_id, "overall_status": "no_data"}

    window_end = obs_idx.max()
    window_start = window_end - pd.Timedelta(days=recent_days)
    recent_df = raw_df.loc[window_start:window_end]

    # 1. Recent sensor-health / data-quality check
    quality = run_quality_report(
        station_id, recent_df, min_flatline_hours=6, min_gap_hours=6
    )

    # 2. Feature & target distribution drift (PSI + KS)
    feature_checks: dict[str, dict] = {}
    dist_status = "healthy"
    for col in DRIFT_FEATURES:
        if col not in reference_data or col not in recent_df.columns:
            continue
        ref_vals = _clean_finite(reference_data[col])
        cur_vals = _clean_finite(recent_df[col].to_numpy())
        if col == "pm25":
            # Exclude physically invalid negatives from distribution shift math
            cur_vals = cur_vals[cur_vals >= 0]

        if ref_vals.size < MIN_DRIFT_SAMPLES or cur_vals.size < MIN_DRIFT_SAMPLES:
            feature_checks[col] = {
                "status": "insufficient_data",
                "n_ref": int(ref_vals.size),
                "n_cur": int(cur_vals.size),
            }
            continue

        psi_val = calculate_psi(ref_vals, cur_vals)
        psi_status = classify_psi(psi_val)
        ks = run_ks_test(ref_vals, cur_vals)

        if psi_status == "drift":
            dist_status = "drift"
        elif psi_status == "warning" and dist_status == "healthy":
            dist_status = "warning"

        feature_checks[col] = {
            "psi": round(psi_val, 4),
            "status": psi_status,
            "ks_stat": ks["statistic"],
            "ks_p_value": ks["p_value"],
            "ks_drifted": ks["drifted"],
            "ref_median": round(float(np.median(ref_vals)), 2),
            "cur_median": round(float(np.median(cur_vals)), 2),
            "n_ref": ks["n_ref"],
            "n_cur": ks["n_cur"],
        }

    # 3. Rolling forecast-error check against logged ground-truth actuals
    if matched_logs_df is None or matched_logs_df.empty:
        performance = {"status": "no_matched_logs", "n_matched": 0}
    else:
        performance = evaluate_rolling_error(
            matched_logs_df["actual_pm25"].to_numpy(),
            matched_logs_df["predicted_pm25"].to_numpy(),
            baseline_mae=baseline_mae,
        )

    # Combine into one operational health status (KS alone is advisory on hourly series)
    quality_status = "healthy"
    if quality.get("negative_count", 0) > 0 or quality.get("flatline_run_count", 0) > 0:
        quality_status = "drift"
    elif quality.get("gaps_ge_threshold", 0) > 0:
        quality_status = "warning"

    statuses = [dist_status, quality_status]
    if performance["status"] in ("warning", "drift"):
        statuses.append(performance["status"])

    if "drift" in statuses:
        overall = "drift"
    elif "warning" in statuses:
        overall = "warning"
    else:
        overall = "healthy"

    return {
        "station_id": station_id,
        "window_start": window_start.isoformat(),
        "window_end": window_end.isoformat(),
        "overall_status": overall,
        "distribution_status": dist_status,
        "quality_status": quality_status,
        "features": feature_checks,
        "performance": performance,
        "quality": quality,
    }