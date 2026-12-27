import math
import warnings

import numpy as np


def compute_conformal_quantile(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    alpha: float = 0.10,
) -> float:
    """Compute the split conformal radius q for target coverage (1 - alpha)."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be strictly between 0 and 1.")

    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.shape != yp.shape:
        raise ValueError("y_true and y_pred must have the same shape.")
    if yt.size == 0:
        raise ValueError("Calibration set cannot be empty.")
    if not (np.all(np.isfinite(yt)) and np.all(np.isfinite(yp))):
        raise ValueError("Calibration arrays must contain only finite values.")

    scores = np.sort(np.abs(yt - yp))
    n = scores.size

    # 1-based rank ceil((n + 1) * (1 - alpha)), rounded lightly to avoid FP overshoot
    rank_1based = math.ceil(round((n + 1) * (1.0 - alpha), 12))
    if rank_1based > n:
        warnings.warn(
            f"Calibration set too small (n={n}) for alpha={alpha}; "
            "clamping quantile to the largest observed residual.",
            RuntimeWarning,
            stacklevel=2,
        )
    idx = min(n - 1, max(0, rank_1based - 1))
    return float(scores[idx])


def apply_conformal_interval(
    y_pred: np.ndarray,
    q: float,
    clip_min: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (lower, upper) intervals centered on y_pred, clipped at clip_min."""
    yp = np.asarray(y_pred, dtype=float)
    lower = np.maximum(clip_min, yp - q)
    upper = np.maximum(clip_min, yp + q)
    return lower, upper


def evaluate_interval_coverage(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    if not (yt.shape == lo.shape == hi.shape) or yt.size == 0:
        raise ValueError("y_true, lower, and upper must be non-empty and match in shape.")
    covered = (yt >= lo) & (yt <= hi)
    return {
        "coverage": float(np.mean(covered)),
        "mean_width": float(np.mean(hi - lo)),
    }