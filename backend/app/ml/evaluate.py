import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from app.ml.conformal import (
    apply_conformal_interval,
    compute_conformal_quantile,
    evaluate_interval_coverage,
)
from app.ml.features import FEATURE_COLS, build_feature_matrix, get_training_frame

# Regularized CPU-friendly defaults; L1 beat L2 on all 3 stations in CV
DEFAULT_LGBM_PARAMS: dict = {
    "objective": "regression_l1",
    "learning_rate": 0.05,
    "n_estimators": 250,
    "num_leaves": 15,
    "min_child_samples": 30,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}

CANDIDATE_SPECS: list[dict] = [
    {"model_name": "seasonal_naive", "target_mode": "seasonal_naive", "overrides": None},
    {"model_name": "lgbm_level_l1", "target_mode": "level", "overrides": {"objective": "regression_l1"}},
    {"model_name": "lgbm_delta_l1", "target_mode": "delta", "overrides": {"objective": "regression_l1"}},
]


def build_lgbm_model(overrides: dict | None = None) -> LGBMRegressor:
    params = {**DEFAULT_LGBM_PARAMS, **(overrides or {})}
    return LGBMRegressor(**params)


def predict_with_mode(
    model: LGBMRegressor | None,
    X: pd.DataFrame,
    naive_pred: np.ndarray,
    target_mode: str,
) -> np.ndarray:
    nv = np.asarray(naive_pred, dtype=float)
    if target_mode == "seasonal_naive":
        return np.maximum(0.0, nv)
    if model is None:
        raise ValueError(f"Model is required for target_mode={target_mode!r}")
    raw = np.asarray(model.predict(X), dtype=float)
    preds = (nv + raw) if target_mode == "delta" else raw
    return np.maximum(0.0, preds)


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def make_expanding_folds(
    train_df: pd.DataFrame,
    n_splits: int = 4,
    initial_train_frac: float = 0.50,
    min_train_rows: int = 200,
    min_val_rows: int = 48,
) -> list[tuple[int, pd.DataFrame, pd.DataFrame]]:
    """Create chronological expanding folds with a target_at purge gap."""
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2.")
    ordered = train_df.sort_index()
    n = len(ordered)
    start_idx = int(n * initial_train_frac)
    val_size = (n - start_idx) // n_splits
    if val_size < min_val_rows:
        raise ValueError(
            f"Not enough rows ({n}) for {n_splits} folds of >= {min_val_rows} val rows."
        )

    folds: list[tuple[int, pd.DataFrame, pd.DataFrame]] = []
    for k in range(n_splits):
        val_start_pos = start_idx + k * val_size
        val_end_pos = n if k == n_splits - 1 else (val_start_pos + val_size)

        val_df = ordered.iloc[val_start_pos:val_end_pos]
        val_start_origin = val_df.index.min()

        # Purge rule: drop training rows whose target_at wasn't observable yet
        raw_train = ordered.iloc[:val_start_pos]
        tr_df = raw_train.loc[raw_train["target_at"] <= val_start_origin]

        if len(tr_df) < min_train_rows:
            raise ValueError(
                f"Fold {k + 1} has only {len(tr_df)} purged train rows "
                f"(need >= {min_train_rows})."
            )
        folds.append((k + 1, tr_df, val_df))

    return folds


def evaluate_station(
    raw_df: pd.DataFrame,
    horizon_hours: int = 24,
    n_splits: int = 4,
    alpha: float = 0.10,
    target_mode: str = "level",
    model_name: str | None = None,
    lgbm_overrides: dict | None = None,
) -> dict:
    """Run purged rolling CV for a single candidate plus forward conformal check."""
    if target_mode not in ("seasonal_naive", "level", "delta"):
        raise ValueError(f"Unsupported target_mode: {target_mode!r}")

    feat_df = build_feature_matrix(raw_df, horizon_hours=horizon_hours)
    train_df = get_training_frame(feat_df).dropna(subset=["seasonal_naive_pred"])
    folds = make_expanding_folds(train_df, n_splits=n_splits)

    fold_reports: list[dict] = []
    oof_parts: list[pd.DataFrame] = []
    fold_mases: list[float] = []
    last_model: LGBMRegressor | None = None

    for fold_num, tr_df, va_df in folds:
        X_train = tr_df[FEATURE_COLS]
        y_train = tr_df["target_pm25"].to_numpy(dtype=float)
        naive_train = tr_df["seasonal_naive_pred"].to_numpy(dtype=float)

        X_val = va_df[FEATURE_COLS]
        y_val = va_df["target_pm25"].to_numpy(dtype=float)
        naive_val = va_df["seasonal_naive_pred"].to_numpy(dtype=float)

        if target_mode == "seasonal_naive":
            model = None
        else:
            y_fit = (y_train - naive_train) if target_mode == "delta" else y_train
            model = build_lgbm_model(lgbm_overrides)
            model.fit(X_train, y_fit)
            last_model = model

        y_pred = predict_with_mode(model, X_val, naive_val, target_mode)

        val_mae = _mae(y_val, y_pred)
        val_rmse = _rmse(y_val, y_pred)
        val_naive_mae = _mae(y_val, naive_val)

        in_sample_scale = _mae(y_train, naive_train)
        fold_mase = val_mae / in_sample_scale if in_sample_scale > 1e-9 else float("nan")
        if np.isfinite(fold_mase):
            fold_mases.append(fold_mase)

        fold_reports.append(
            {
                "fold": fold_num,
                "train_rows": int(len(tr_df)),
                "val_rows": int(len(va_df)),
                "val_start": va_df.index.min().strftime("%Y-%m-%d"),
                "val_end": va_df.index.max().strftime("%Y-%m-%d"),
                "mae": round(val_mae, 2),
                "rmse": round(val_rmse, 2),
                "naive_mae": round(val_naive_mae, 2),
                "mase": round(fold_mase, 3) if np.isfinite(fold_mase) else None,
            }
        )

        oof_parts.append(
            pd.DataFrame(
                {
                    "origin_at": va_df.index,
                    "target_at": va_df["target_at"].to_numpy(),
                    "fold": fold_num,
                    "y_true": y_val,
                    "y_pred": y_pred,
                    "naive_pred": naive_val,
                    "abs_error": np.abs(y_val - y_pred),
                }
            )
        )

    oof_df = pd.concat(oof_parts, ignore_index=True)
    yt_all = oof_df["y_true"].to_numpy(dtype=float)
    yp_all = oof_df["y_pred"].to_numpy(dtype=float)
    nv_all = oof_df["naive_pred"].to_numpy(dtype=float)

    pooled_mae = _mae(yt_all, yp_all)
    pooled_rmse = _rmse(yt_all, yp_all)
    pooled_naive_mae = _mae(yt_all, nv_all)
    pooled_naive_rmse = _rmse(yt_all, nv_all)
    mean_mase = float(np.mean(fold_mases)) if fold_mases else float("nan")
    improvement_pct = (
        100.0 * (pooled_naive_mae - pooled_mae) / pooled_naive_mae
        if pooled_naive_mae > 1e-9
        else 0.0
    )

    early = oof_df[oof_df["fold"] < n_splits]
    final = oof_df[oof_df["fold"] == n_splits]

    q_earlier = compute_conformal_quantile(
        early["y_true"].to_numpy(), early["y_pred"].to_numpy(), alpha=alpha
    )
    lo_final, hi_final = apply_conformal_interval(
        final["y_pred"].to_numpy(), q_earlier, clip_min=0.0
    )
    final_cov = evaluate_interval_coverage(final["y_true"].to_numpy(), lo_final, hi_final)
    q_pooled = compute_conformal_quantile(yt_all, yp_all, alpha=alpha)

    top_features: list[tuple[str, float]] = []
    if last_model is not None:
        gains = last_model.booster_.feature_importance(importance_type="gain")
        top_features = [
            (name, round(float(score), 1))
            for name, score in sorted(
                zip(FEATURE_COLS, gains), key=lambda item: item[1], reverse=True
            )[:6]
        ]

    resolved_name = model_name or (
        "seasonal_naive" if target_mode == "seasonal_naive" else f"lgbm_{target_mode}"
    )
    return {
        "model_name": resolved_name,
        "target_mode": target_mode,
        "objective": None
        if target_mode == "seasonal_naive"
        else (lgbm_overrides or {}).get("objective", DEFAULT_LGBM_PARAMS["objective"]),
        "horizon_hours": horizon_hours,
        "n_splits": n_splits,
        "n_total_train_rows": int(len(train_df)),
        "metrics": {
            "mae": round(pooled_mae, 2),
            "rmse": round(pooled_rmse, 2),
            "baseline_mae": round(pooled_naive_mae, 2),
            "baseline_rmse": round(pooled_naive_rmse, 2),
            "mase": round(mean_mase, 3) if np.isfinite(mean_mase) else None,
            "improvement_pct": round(improvement_pct, 1),
            "beats_baseline": bool(pooled_mae < pooled_naive_mae),
        },
        "conformal": {
            "alpha": alpha,
            "q90_from_earlier_folds": round(q_earlier, 2),
            "q90_pooled": round(q_pooled, 2),
            "final_fold_coverage": round(final_cov["coverage"], 3),
            "final_fold_mean_width": round(final_cov["mean_width"], 2),
        },
        "folds": fold_reports,
        "top_features": top_features,
        "oof_df": oof_df,
    }


def evaluate_candidates(
    raw_df: pd.DataFrame,
    horizon_hours: int = 24,
    n_splits: int = 4,
    alpha: float = 0.10,
) -> tuple[dict, list[dict]]:
    """Evaluate all configured candidates and return (winner, all_results)."""
    results = [
        evaluate_station(
            raw_df,
            horizon_hours=horizon_hours,
            n_splits=n_splits,
            alpha=alpha,
            target_mode=spec["target_mode"],
            model_name=spec["model_name"],
            lgbm_overrides=spec["overrides"],
        )
        for spec in CANDIDATE_SPECS
    ]
    winner = min(results, key=lambda r: r["metrics"]["mae"])
    return winner, results