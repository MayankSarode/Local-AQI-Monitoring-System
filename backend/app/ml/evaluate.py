import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from app.ml.conformal import (
    apply_asym_log_conformal_interval,
    backtest_conformal_strategy,
    compute_asym_log_conformal_quantiles,
    compute_conformal_quantile_from_scores,
)
from app.ml.features import FEATURE_COLS, build_feature_matrix, get_training_frame
from sklearn.ensemble import VotingRegressor
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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
    "n_jobs": 2,
    "verbose": -1,
}

CANDIDATE_SPECS: list[dict] = [
    {"model_name": "seasonal_naive", "target_mode": "seasonal_naive", "model_type": "naive", "overrides": None},
    {"model_name": "lgbm_level_l1", "target_mode": "level", "model_type": "lgbm", "overrides": {"objective": "regression_l1"}},
    {"model_name": "lgbm_delta_l1", "target_mode": "delta", "model_type": "lgbm", "overrides": {"objective": "regression_l1"}},
    # {"model_name": "mlp_delta", "target_mode": "delta", "model_type": "mlp", "overrides": None},
    # {"model_name": "ensemble_lgbm_mlp_level", "target_mode": "level", "model_type": "ensemble", "overrides": {"objective": "regression_l1"}},
    # {"model_name": "ensemble_lgbm_mlp_delta", "target_mode": "delta", "model_type": "ensemble", "overrides": {"objective": "regression_l1"}},
]


DEFAULT_CONFORMAL_METHOD = "rolling_log_asym"
DEFAULT_CONFORMAL_WINDOW_HOURS = 336
DEFAULT_CONFORMAL_MIN_SAMPLES = 48


def build_lgbm_model(overrides: dict | None = None) -> LGBMRegressor:
    params = {**DEFAULT_LGBM_PARAMS, **(overrides or {})}
    return LGBMRegressor(**params)

def build_mlp_model() -> Pipeline:
    """CPU-friendly tabular neural net with fold-safe imputation & scaling."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPRegressor(
                    hidden_layer_sizes=(32, 16),
                    activation="relu",
                    alpha=1e-2,          # L2 regularization to curb overfitting
                    batch_size=64,
                    learning_rate_init=1e-3,
                    max_iter=80,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=10,
                    random_state=42,
                ),
            ),
        ]
    )


def build_candidate_model(model_type: str, overrides: dict | None = None):
    if model_type == "naive":
        return None
    if model_type == "lgbm":
        return build_lgbm_model(overrides)
    if model_type == "mlp":
        return build_mlp_model()
    if model_type == "ensemble":
        return VotingRegressor(
            estimators=[
                ("lgbm", build_lgbm_model(overrides)),
                ("mlp", build_mlp_model()),
            ],
            weights=[0.65, 0.35],
        )
    raise ValueError(f"Unsupported model_type: {model_type!r}")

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


def _interval_score(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.10,
) -> float:
    width = upper - lower
    below = np.maximum(0.0, lower - y_true)
    above = np.maximum(0.0, y_true - upper)
    return float(np.mean(width + (2.0 / alpha) * (below + above)))


def _backtest_rolling_log(
    oof_df: pd.DataFrame,
    eval_fold: int,
    alpha: float = 0.10,
    window_hours: int = DEFAULT_CONFORMAL_WINDOW_HOURS,
    min_cal_samples: int = DEFAULT_CONFORMAL_MIN_SAMPLES,
) -> dict:
    """Causal rolling asymmetric split conformal backtest in log1p space on eval_fold."""
    df = oof_df.assign(
        origin_utc=pd.to_datetime(oof_df["origin_at"], utc=True),
        target_utc=pd.to_datetime(oof_df["target_at"], utc=True),
    ).sort_values("origin_utc")

    eval_rows = df.loc[df["fold"] == eval_fold]
    lowers: list[float] = []
    uppers: list[float] = []
    y_trues: list[float] = []
    q_lo_vals: list[float] = []
    q_hi_vals: list[float] = []

    half_alpha = alpha / 2.0

    for row in eval_rows.itertuples(index=False):
        cutoff_hi = row.origin_utc
        cutoff_lo = cutoff_hi - pd.Timedelta(hours=window_hours)

        # Causal calibration: only past errors whose target_at was already observable
        cal = df.loc[(df["target_utc"] <= cutoff_hi) & (df["target_utc"] >= cutoff_lo)]
        if len(cal) < min_cal_samples:
            cal = df.loc[df["target_utc"] <= cutoff_hi].tail(min_cal_samples)

        q_lo_log = compute_conformal_quantile_from_scores(
            cal["log_err_lo"].to_numpy(dtype=float),
            alpha=half_alpha,
            warn_on_clamp=False,
        )
        q_hi_log = compute_conformal_quantile_from_scores(
            cal["log_err_hi"].to_numpy(dtype=float),
            alpha=half_alpha,
            warn_on_clamp=False,
        )

        lo, hi = apply_asym_log_conformal_interval(
            np.array([row.y_pred]), q_lo_log, q_hi_log, clip_min=0.0
        )
        lowers.append(float(lo[0]))
        uppers.append(float(hi[0]))
        y_trues.append(float(row.y_true))
        q_lo_vals.append(float(q_lo_log))
        q_hi_vals.append(float(q_hi_log))

    yt = np.asarray(y_trues, dtype=float)
    lo_arr = np.asarray(lowers, dtype=float)
    hi_arr = np.asarray(uppers, dtype=float)
    covered = (yt >= lo_arr) & (yt <= hi_arr)

    return {
        "coverage": float(np.mean(covered)) if yt.size else 0.0,
        "mean_width": float(np.mean(hi_arr - lo_arr)) if yt.size else 0.0,
        "interval_score": _interval_score(yt, lo_arr, hi_arr, alpha=alpha) if yt.size else 0.0,
        "q_min": float(np.min(q_hi_vals)) if q_hi_vals else 0.0,
        "q_max": float(np.max(q_hi_vals)) if q_hi_vals else 0.0,
        "q_lo_min": float(np.min(q_lo_vals)) if q_lo_vals else 0.0,
        "q_lo_max": float(np.max(q_lo_vals)) if q_lo_vals else 0.0,
        "q_hi_min": float(np.min(q_hi_vals)) if q_hi_vals else 0.0,
        "q_hi_max": float(np.max(q_hi_vals)) if q_hi_vals else 0.0,
    }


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
    conformal_window_hours: int = DEFAULT_CONFORMAL_WINDOW_HOURS,
    conformal_min_samples: int = DEFAULT_CONFORMAL_MIN_SAMPLES,
    model_type: str = "lgbm",
) -> dict:
    """Run purged rolling CV for a single candidate plus asymmetric rolling log conformal check."""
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
            if target_mode == "seasonal_naive":
                model = None
            else:
                y_fit = (y_train - naive_train) if target_mode == "delta" else y_train
                model = build_candidate_model(model_type, lgbm_overrides)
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
                    "log_abs_error": np.abs(
                        np.log1p(np.maximum(0.0, y_val))
                        - np.log1p(np.maximum(0.0, y_pred))
                    ),
                    "log_err_lo": np.maximum(
                        0.0,
                        np.log1p(np.maximum(0.0, y_pred)) - np.log1p(np.maximum(0.0, y_val)),
                    ),
                    "log_err_hi": np.maximum(
                        0.0,
                        np.log1p(np.maximum(0.0, y_val)) - np.log1p(np.maximum(0.0, y_pred)),
                    ),
                    "roll_std_24h": va_df["pm25_roll_std_24h"].to_numpy(dtype=float),
                    "roll_mean_24h": va_df["pm25_roll_mean_24h"].to_numpy(dtype=float),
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

    static_bt = backtest_conformal_strategy(
        oof_df, method="static", eval_fold=n_splits, alpha=alpha
    )
    rolling_log_bt = _backtest_rolling_log(
        oof_df,
        eval_fold=n_splits,
        alpha=alpha,
        window_hours=conformal_window_hours,
        min_cal_samples=conformal_min_samples,
    )

    _, q_pooled_hi = compute_asym_log_conformal_quantiles(yt_all, yp_all, alpha=alpha)
    early = oof_df.loc[oof_df["fold"] < n_splits]
    _, q_earlier_hi = compute_asym_log_conformal_quantiles(
        early["y_true"].to_numpy(dtype=float),
        early["y_pred"].to_numpy(dtype=float),
        alpha=alpha,
    )

    oof_sorted = oof_df.assign(
        target_utc=pd.to_datetime(oof_df["target_at"], utc=True)
    ).sort_values("target_utc")
    latest_target = oof_sorted["target_utc"].max()
    cutoff = latest_target - pd.Timedelta(hours=conformal_window_hours)
    recent_oof = oof_sorted.loc[oof_sorted["target_utc"] >= cutoff]
    if len(recent_oof) < conformal_min_samples:
        recent_oof = oof_sorted.tail(conformal_min_samples)

    q_lo_live, q_hi_live = compute_asym_log_conformal_quantiles(
        recent_oof["y_true"].to_numpy(dtype=float),
        recent_oof["y_pred"].to_numpy(dtype=float),
        alpha=alpha,
    )

    top_features: list[tuple[str, float]] = []
    lgbm_est = None
    if isinstance(last_model, LGBMRegressor):
        lgbm_est = last_model
    elif isinstance(last_model, VotingRegressor):
        lgbm_est = last_model.named_estimators_.get("lgbm")

    if lgbm_est is not None:
        gains = lgbm_est.booster_.feature_importance(importance_type="gain")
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
        "model_type": model_type,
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
            "method": DEFAULT_CONFORMAL_METHOD,
            "alpha": alpha,
            "window_hours": conformal_window_hours,
            "min_cal_samples": conformal_min_samples,
            "q90_live": round(q_hi_live, 4),
            "q90_lo_live": round(q_lo_live, 4),
            "q90_hi_live": round(q_hi_live, 4),
            "q90_pooled": round(q_pooled_hi, 4),
            "q90_from_earlier_folds": round(q_earlier_hi, 4),
            "final_fold_coverage": round(rolling_log_bt["coverage"], 3),
            "final_fold_mean_width": round(rolling_log_bt["mean_width"], 2),
            "final_fold_interval_score": round(rolling_log_bt["interval_score"], 2),
            "final_fold_q_range": [
                round(rolling_log_bt["q_min"], 4),
                round(rolling_log_bt["q_max"], 4),
            ],
            "static_final_fold_coverage": round(static_bt["coverage"], 3),
            "static_final_fold_interval_score": round(static_bt["interval_score"], 2),
            "live_cal_samples": int(len(recent_oof)),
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
    conformal_window_hours: int = DEFAULT_CONFORMAL_WINDOW_HOURS,
    conformal_min_samples: int = DEFAULT_CONFORMAL_MIN_SAMPLES,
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
            model_type=spec["model_type"],
            lgbm_overrides=spec["overrides"],
            conformal_window_hours=conformal_window_hours,
            conformal_min_samples=conformal_min_samples,
        )
        for spec in CANDIDATE_SPECS
    ]
    winner = min(results, key=lambda r: r["metrics"]["mae"])
    return winner, results