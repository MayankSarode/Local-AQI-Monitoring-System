import math
import warnings

import numpy as np
import pandas as pd

CONFORMAL_METHODS: tuple[str, ...] = (
    "static",
    "rolling",
    "normalized",
    "rolling_normalized",
    "rolling_aci",
)


def compute_conformal_quantile_from_scores(
    scores: np.ndarray,
    alpha: float = 0.10,
    warn_on_clamp: bool = True,
) -> float:
    """Compute finite-sample conformal quantile from non-negative conformity scores."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be strictly between 0 and 1.")

    sc = np.asarray(scores, dtype=float).ravel()
    if sc.size == 0:
        raise ValueError("Calibration scores cannot be empty.")
    if not np.all(np.isfinite(sc)):
        raise ValueError("Calibration scores must contain only finite values.")

    sc_sorted = np.sort(sc)
    n = sc_sorted.size
    # 1-based rank ceil((n + 1) * (1 - alpha)), lightly rounded against FP overshoot
    rank_1based = math.ceil(round((n + 1) * (1.0 - alpha), 12))
    if rank_1based > n and warn_on_clamp:
        warnings.warn(
            f"Calibration set too small (n={n}) for alpha={alpha:.4f}; "
            "clamping quantile to the largest observed score.",
            RuntimeWarning,
            stacklevel=2,
        )
    idx = min(n - 1, max(0, rank_1based - 1))
    return float(sc_sorted[idx])


def compute_conformal_quantile(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    alpha: float = 0.10,
    warn_on_clamp: bool = True,
) -> float:
    """Compute the split conformal radius q for target coverage (1 - alpha)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.shape != yp.shape:
        raise ValueError("y_true and y_pred must have the same shape.")
    if not (np.all(np.isfinite(yt)) and np.all(np.isfinite(yp))):
        raise ValueError("Calibration arrays must contain only finite values.")
    return compute_conformal_quantile_from_scores(
        np.abs(yt - yp), alpha=alpha, warn_on_clamp=warn_on_clamp
    )

import math
import numpy as np


def compute_log_conformal_quantile(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    alpha: float = 0.10,
) -> float:
    """Finite-sample split conformal quantile in log1p space."""
    yt = np.log1p(np.maximum(0.0, np.asarray(y_true, dtype=float)))
    yp = np.log1p(np.maximum(0.0, np.asarray(y_pred, dtype=float)))
    scores = np.abs(yt - yp)
    scores = scores[np.isfinite(scores)]
    n = len(scores)
    if n == 0:
        return 0.0
    rank = int(math.ceil((n + 1) * (1.0 - alpha)))
    rank = min(max(rank, 1), n)
    return float(np.sort(scores)[rank - 1])


def apply_log_conformal_interval(
    y_pred: np.ndarray,
    q_log: float,
    clip_min: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply symmetric log1p-space quantile, returning multiplicative bounds."""
    yp_log = np.log1p(np.maximum(0.0, np.asarray(y_pred, dtype=float)))
    lower = np.expm1(yp_log - q_log)
    upper = np.expm1(yp_log + q_log)
    if clip_min is not None:
        lower = np.maximum(clip_min, lower)
        upper = np.maximum(clip_min, upper)
    return lower, upper

def resolve_min_scale(
    scales: np.ndarray,
    floor_percentile: float = 10.0,
    absolute_floor: float = 1.0,
) -> float:
    """Choose a station-aware scale floor from training/early scales."""
    arr = np.asarray(scales, dtype=float).ravel()
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if arr.size == 0:
        return float(absolute_floor)
    return float(max(absolute_floor, np.percentile(arr, floor_percentile)))


def _safe_scale(scales: np.ndarray, min_scale: float) -> np.ndarray:
    arr = np.asarray(scales, dtype=float)
    return np.where(np.isfinite(arr), np.maximum(arr, min_scale), min_scale)


def compute_normalized_conformal_quantile(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scales: np.ndarray,
    alpha: float = 0.10,
    min_scale: float = 1.0,
    warn_on_clamp: bool = True,
) -> float:
    """Compute normalized conformal multiplier q_norm on |y - y_hat| / max(scale, min_scale)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    sc = _safe_scale(scales, min_scale)
    if not (yt.shape == yp.shape == sc.shape):
        raise ValueError("y_true, y_pred, and scales must have the same shape.")
    if not (np.all(np.isfinite(yt)) and np.all(np.isfinite(yp))):
        raise ValueError("Calibration arrays must contain only finite values.")
    return compute_conformal_quantile_from_scores(
        np.abs(yt - yp) / sc, alpha=alpha, warn_on_clamp=warn_on_clamp
    )


def apply_conformal_interval(
    y_pred: np.ndarray,
    q: float | np.ndarray,
    clip_min: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (lower, upper) intervals centered on y_pred, clipped at clip_min."""
    yp = np.asarray(y_pred, dtype=float)
    radius = np.asarray(q, dtype=float)
    lower = np.maximum(clip_min, yp - radius)
    upper = np.maximum(clip_min, yp + radius)
    return lower, upper

def compute_asym_log_conformal_quantiles(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    alpha: float = 0.10,
) -> tuple[float, float]:
    """Separate one-sided conformal quantiles (q_lo_log, q_hi_log) in log1p space.

    Uses alpha / 2 on each side so the combined two-sided interval targets
    (1 - alpha) coverage without letting downward drops inflate the upper bound.
    """
    yt = np.log1p(np.maximum(0.0, np.asarray(y_true, dtype=float)))
    yp = np.log1p(np.maximum(0.0, np.asarray(y_pred, dtype=float)))

    lo_scores = np.maximum(0.0, yp - yt)  # downside misses only
    hi_scores = np.maximum(0.0, yt - yp)  # upside misses only

    q_lo = compute_conformal_quantile_from_scores(
        lo_scores[np.isfinite(lo_scores)], alpha=alpha / 2.0, warn_on_clamp=False
    )
    q_hi = compute_conformal_quantile_from_scores(
        hi_scores[np.isfinite(hi_scores)], alpha=alpha / 2.0, warn_on_clamp=False
    )
    return q_lo, q_hi


def apply_asym_log_conformal_interval(
    y_pred: np.ndarray,
    q_lo_log: float,
    q_hi_log: float,
    clip_min: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply asymmetric log1p-space quantiles and map back to raw PM2.5."""
    yp_log = np.log1p(np.maximum(0.0, np.asarray(y_pred, dtype=float)))
    lower = np.expm1(np.maximum(0.0, yp_log - q_lo_log))
    upper = np.expm1(yp_log + q_hi_log)
    if clip_min is not None:
        lower = np.maximum(clip_min, lower)
        upper = np.maximum(clip_min, upper)
    return lower, upper

def apply_normalized_conformal_interval(
    y_pred: np.ndarray,
    q_norm: float | np.ndarray,
    scales: np.ndarray,
    min_scale: float = 1.0,
    clip_min: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (lower, upper, half_width) scaled by local causal volatility."""
    half_width = np.asarray(q_norm, dtype=float) * _safe_scale(scales, min_scale)
    lower, upper = apply_conformal_interval(y_pred, half_width, clip_min=clip_min)
    return lower, upper, half_width


def evaluate_interval_coverage(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.10,
) -> dict[str, float]:
    """Evaluate empirical coverage, width stats, and Winkler/Interval Score."""
    yt = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    if not (yt.shape == lo.shape == hi.shape) or yt.size == 0:
        raise ValueError("y_true, lower, and upper must be non-empty and match in shape.")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be strictly between 0 and 1.")

    covered = (yt >= lo) & (yt <= hi)
    width = hi - lo
    below_pen = (2.0 / alpha) * np.maximum(0.0, lo - yt)
    above_pen = (2.0 / alpha) * np.maximum(0.0, yt - hi)
    interval_score = width + below_pen + above_pen

    return {
        "coverage": float(np.mean(covered)),
        "mean_width": float(np.mean(width)),
        "median_width": float(np.median(width)),
        "interval_score": float(np.mean(interval_score)),
    }


def _to_utc_seconds(values) -> np.ndarray:
    """Convert datetime-like column/index safely across pandas 2.x and 3.x."""
    return pd.to_datetime(values, utc=True).to_numpy(dtype="datetime64[s]")


def _select_matured_indices(
    target_ts: np.ndarray,
    current_origin: np.datetime64,
    window_hours: int | None,
    min_cal_samples: int,
) -> np.ndarray:
    matured = np.flatnonzero(target_ts <= current_origin)
    if matured.size == 0:
        return matured
    if window_hours is None:
        return matured
    cutoff = current_origin - np.timedelta64(window_hours, "h")
    in_window = matured[target_ts[matured] >= cutoff]
    if in_window.size >= min_cal_samples:
        return in_window
    if matured.size <= min_cal_samples:
        return matured
    order = np.argsort(target_ts[matured])
    return matured[order[-min_cal_samples:]]


def backtest_conformal_strategy(
    oof_df: pd.DataFrame,
    method: str = "static",
    eval_fold: int | None = None,
    alpha: float = 0.10,
    scale_col: str = "roll_std_24h",
    window_hours: int = 336,
    min_cal_samples: int = 48,
    aci_gamma: float = 0.02,
    aci_alpha_min: float = 0.005,
    aci_alpha_max: float = 0.50,
    clip_min: float = 0.0,
) -> dict:
    """Strictly causal walk-forward conformal backtest on eval_fold.

    Every calibration residual satisfies target_at <= current origin_at so
    unmatured horizon targets never leak into interval widths or ACI updates.
    """
    if method not in CONFORMAL_METHODS:
        raise ValueError(f"Unsupported method {method!r}; choose from {CONFORMAL_METHODS}.")

    df = oof_df.sort_values("origin_at").reset_index(drop=True)
    target_fold = int(df["fold"].max()) if eval_fold is None else int(eval_fold)

    origin_ts = _to_utc_seconds(df["origin_at"])
    target_ts = _to_utc_seconds(df["target_at"])
    folds = df["fold"].to_numpy(dtype=int)
    yt_all = df["y_true"].to_numpy(dtype=float)
    yp_all = df["y_pred"].to_numpy(dtype=float)
    abs_err_all = np.abs(yt_all - yp_all)

    eval_mask = folds == target_fold
    if not np.any(eval_mask):
        raise ValueError(f"No rows found for eval_fold={target_fold}.")

    eval_idx = np.flatnonzero(eval_mask)
    first_eval_origin = origin_ts[eval_idx[0]]
    early_matured = (folds < target_fold) & (target_ts <= first_eval_origin)
    if not np.any(early_matured):
        raise ValueError("No matured early-fold residuals available before eval_fold.")

    uses_scale = method in ("normalized", "rolling_normalized")
    min_scale: float | None = None
    safe_scale_all: np.ndarray | None = None
    norm_scores_all: np.ndarray | None = None
    if uses_scale:
        if scale_col not in df.columns:
            raise ValueError(f"oof_df is missing required scale_col={scale_col!r}.")
        raw_scales = df[scale_col].to_numpy(dtype=float)
        min_scale = resolve_min_scale(raw_scales[early_matured])
        safe_scale_all = _safe_scale(raw_scales, min_scale)
        norm_scores_all = abs_err_all / safe_scale_all

    n_eval = eval_idx.size
    lowers = np.empty(n_eval, dtype=float)
    uppers = np.empty(n_eval, dtype=float)
    half_widths = np.empty(n_eval, dtype=float)

    if method == "static":
        q_static = compute_conformal_quantile_from_scores(
            abs_err_all[early_matured], alpha=alpha, warn_on_clamp=False
        )
        half_widths.fill(q_static)
        lowers, uppers = apply_conformal_interval(yp_all[eval_idx], q_static, clip_min)

    elif method == "normalized":
        assert safe_scale_all is not None and norm_scores_all is not None and min_scale is not None
        q_norm = compute_conformal_quantile_from_scores(
            norm_scores_all[early_matured], alpha=alpha, warn_on_clamp=False
        )
        lowers, uppers, half_widths = apply_normalized_conformal_interval(
            yp_all[eval_idx], q_norm, safe_scale_all[eval_idx], min_scale, clip_min
        )

    else:
        alpha_t = alpha
        pending: list[tuple[np.datetime64, int]] = []

        for out_pos, row_i in enumerate(eval_idx):
            cur_origin = origin_ts[row_i]

            # Update ACI rate once for each issued eval-fold forecast that just matured
            if method == "rolling_aci" and pending:
                matured_now = [item for item in pending if item[0] <= cur_origin]
                if matured_now:
                    matured_now.sort(key=lambda item: item[0])
                    for _, was_miss in matured_now:
                        alpha_t = float(
                            np.clip(
                                alpha_t + aci_gamma * (alpha - was_miss),
                                aci_alpha_min,
                                aci_alpha_max,
                            )
                        )
                    pending = [item for item in pending if item[0] > cur_origin]

            cal_idx = _select_matured_indices(
                target_ts, cur_origin, window_hours=window_hours, min_cal_samples=min_cal_samples
            )
            if cal_idx.size == 0:
                cal_idx = np.flatnonzero(early_matured)

            if method == "rolling":
                hw = compute_conformal_quantile_from_scores(
                    abs_err_all[cal_idx], alpha=alpha, warn_on_clamp=False
                )
            elif method == "rolling_normalized":
                assert safe_scale_all is not None and norm_scores_all is not None
                q_norm = compute_conformal_quantile_from_scores(
                    norm_scores_all[cal_idx], alpha=alpha, warn_on_clamp=False
                )
                hw = q_norm * float(safe_scale_all[row_i])
            else:  # rolling_aci
                hw = compute_conformal_quantile_from_scores(
                    abs_err_all[cal_idx], alpha=alpha_t, warn_on_clamp=False
                )

            lo = max(clip_min, yp_all[row_i] - hw)
            hi = max(clip_min, yp_all[row_i] + hw)
            lowers[out_pos] = lo
            uppers[out_pos] = hi
            half_widths[out_pos] = hw

            if method == "rolling_aci":
                was_miss = int(not (lo <= yt_all[row_i] <= hi))
                pending.append((target_ts[row_i], was_miss))

    yt_eval = yt_all[eval_idx]
    metrics = evaluate_interval_coverage(yt_eval, lowers, uppers, alpha=alpha)
    target_cov = 1.0 - alpha

    return {
        "method": method,
        "coverage": metrics["coverage"],
        "coverage_gap": metrics["coverage"] - target_cov,
        "mean_width": metrics["mean_width"],
        "median_width": metrics["median_width"],
        "interval_score": metrics["interval_score"],
        "q_min": float(np.min(half_widths)),
        "q_max": float(np.max(half_widths)),
        "min_scale": min_scale,
        "n_eval": int(n_eval),
        "eval_df": pd.DataFrame(
            {
                "origin_at": df["origin_at"].iloc[eval_idx].to_numpy(),
                "target_at": df["target_at"].iloc[eval_idx].to_numpy(),
                "y_true": yt_eval,
                "y_pred": yp_all[eval_idx],
                "lower": lowers,
                "upper": uppers,
                "half_width": half_widths,
            }
        ),
    }


def compare_conformal_strategies(
    oof_df: pd.DataFrame,
    eval_fold: int | None = None,
    alpha: float = 0.10,
    scale_col: str = "roll_std_24h",
    window_hours: int = 336,
    min_cal_samples: int = 48,
    aci_gamma: float = 0.02,
) -> list[dict]:
    """Benchmark all conformal strategies under identical causal Fold-4 conditions."""
    return [
        backtest_conformal_strategy(
            oof_df,
            method=method,
            eval_fold=eval_fold,
            alpha=alpha,
            scale_col=scale_col,
            window_hours=window_hours,
            min_cal_samples=min_cal_samples,
            aci_gamma=aci_gamma,
        )
        for method in CONFORMAL_METHODS
    ]