import argparse
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sqlalchemy import select

from app.db.models import ModelRegistry
from app.db.session import SessionLocal
from app.ml.data import load_active_stations, load_station_series
from app.ml.drift import DRIFT_FEATURES
from app.ml.evaluate import (
    DEFAULT_LGBM_PARAMS,
    build_candidate_model,
    evaluate_candidates,
)
from app.ml.features import FEATURE_COLS, build_feature_matrix, get_training_frame
from app.ml.quality import clean_pm25_series

BACKEND_DIR = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = BACKEND_DIR / "artifacts"


def _build_reference_data(raw_df, train_df) -> dict[str, np.ndarray]:
    ref_slice = raw_df.loc[train_df.index.min() : train_df["target_at"].max()]
    clean_pm25, _ = clean_pm25_series(ref_slice["pm25"])
    ref_data: dict[str, np.ndarray] = {}
    for col in DRIFT_FEATURES:
        series = clean_pm25 if col == "pm25" else ref_slice[col]
        vals = series.to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size > 0:
            ref_data[col] = vals.astype(np.float32)
    return ref_data


def load_artifact(artifact_path: str) -> dict:
    path = Path(artifact_path)
    full_path = path if path.is_absolute() else (BACKEND_DIR / path)
    return joblib.load(full_path)


def train_and_gate_station(
    station_id: int,
    horizon_hours: int = 24,
    n_splits: int = 4,
    alpha: float = 0.10,
) -> dict:
    raw_df = load_station_series(station_id)
    winner, all_results = evaluate_candidates(
        raw_df, horizon_hours=horizon_hours, n_splits=n_splits, alpha=alpha
    )

    feat_df = build_feature_matrix(raw_df, horizon_hours=horizon_hours)
    train_df = get_training_frame(feat_df).dropna(subset=["seasonal_naive_pred"])

    target_mode = winner["target_mode"]
    model_type = winner.get("model_type", "lgbm")
    if target_mode == "seasonal_naive":
        fitted_model = None
    else:
        y_true = train_df["target_pm25"].to_numpy(dtype=float)
        naive_tr = train_df["seasonal_naive_pred"].to_numpy(dtype=float)
        y_fit = (y_true - naive_tr) if target_mode == "delta" else y_true
        obj = winner["objective"] or DEFAULT_LGBM_PARAMS["objective"]
        fitted_model = build_candidate_model(model_type, {"objective": obj})
        fitted_model.fit(train_df[FEATURE_COLS], y_fit)

    now_utc = datetime.now(timezone.utc)
    version = f"v{now_utc:%Y%m%d_%H%M%S}_{winner['model_name']}"
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    rel_artifact = f"artifacts/station_{station_id}_h{horizon_hours}_{version}.joblib"
    full_artifact = BACKEND_DIR / rel_artifact

    ref_data = _build_reference_data(raw_df, train_df)
    c = winner["conformal"]
    oof_sorted = (
        winner["oof_df"]
        .assign(target_utc=pd.to_datetime(winner["oof_df"]["target_at"], utc=True))
        .sort_values("target_utc")
    )
    recent_tail = oof_sorted.tail(c["window_hours"])
    conformal_cal = {
        "method": c["method"],
        "window_hours": c["window_hours"],
        "min_cal_samples": c["min_cal_samples"],
        "target_at_utc": [ts.isoformat() for ts in recent_tail["target_utc"]],
        "abs_errors": recent_tail["abs_error"].to_numpy(dtype=np.float32),
        "log_err_lo": recent_tail["log_err_lo"].to_numpy(dtype=np.float32),
        "log_err_hi": recent_tail["log_err_hi"].to_numpy(dtype=np.float32),
    }

    bundle = {
        "version": version,
        "station_id": station_id,
        "horizon_hours": horizon_hours,
        "model_name": winner["model_name"],
        "target_mode": target_mode,
        "objective": winner["objective"],
        "feature_cols": FEATURE_COLS,
        "model": fitted_model,
        "conformal_method": c["method"],  # "rolling_log_asym"
        "conformal_q90": float(c["q90_live"]),
        "conformal_q90_lo": float(c["q90_lo_live"]),
        "conformal_q90_hi": float(c["q90_hi_live"]),
        "conformal_calibration": conformal_cal,
        "metrics": winner["metrics"],
        "conformal_eval": c,
        "reference_data": ref_data,
        "trained_at": now_utc.isoformat(),
    }
    joblib.dump(bundle, full_artifact)

    m = winner["metrics"]
    if m["mase"] is None or not np.isfinite(m["mase"]):
        raise RuntimeError(f"Invalid MASE computed for station {station_id}")

    promoted = False
    reason = ""
    with SessionLocal() as db:
        active = db.scalars(
            select(ModelRegistry)
            .where(
                ModelRegistry.station_id == station_id,
                ModelRegistry.horizon_hours == horizon_hours,
                ModelRegistry.is_active.is_(True),
            )
            .with_for_update()
        ).first()

        active_file_missing = (
            active is not None and not (BACKEND_DIR / active.artifact_path).exists()
        )

        if active is None:
            promoted = True
            reason = f"Initial active model ({winner['model_name']}; MAE={m['mae']})."
        elif active_file_missing:
            active.is_active = False
            db.flush()  # Satisfy partial unique index before inserting new active row
            promoted = True
            reason = (
                f"Replaced {active.version} because its artifact file was missing on disk "
                f"(MAE {active.mae:.2f} -> {m['mae']:.2f})."
            )
        elif m["mae"] < active.mae:
            active.is_active = False
            db.flush()  # Satisfy partial unique index before inserting new active row
            promoted = True
            reason = (
                f"Promoted over {active.version} "
                f"(MAE {active.mae:.2f} -> {m['mae']:.2f})."
            )
        else:
            promoted = False
            reason = (
                f"Rejected by gate: candidate MAE {m['mae']:.2f} "
                f"did not beat active {active.version} (MAE {active.mae:.2f})."
            )

        reason += (
            f" | conformal={c['method']}({c['window_hours']}h) "
            f"q90_log={c['q90_live']:.4f} F4_cov={c['final_fold_coverage']*100:.1f}%"
        )

        row = ModelRegistry(
            station_id=station_id,
            version=version,
            model_name=winner["model_name"],
            horizon_hours=horizon_hours,
            artifact_path=rel_artifact,
            mae=float(m["mae"]),
            rmse=float(m["rmse"]),
            mase=float(m["mase"]),
            baseline_mae=float(m["baseline_mae"]),
            conformal_q90=float(c["q90_live"]),
            train_rows=int(len(train_df)),
            is_active=promoted,
            notes=reason[:500],
        )
        db.add(row)
        db.commit()

    return {
        "station_id": station_id,
        "version": version,
        "winner": winner,
        "candidates": [
            (r["model_name"], r["metrics"]["mae"], r["metrics"]["rmse"])
            for r in all_results
        ],
        "promoted": promoted,
        "reason": reason,
        "artifact_path": rel_artifact,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--station-id", type=int, default=None)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--splits", type=int, default=4)
    args = parser.parse_args()

    if args.station_id is not None:
        station_ids = [args.station_id]
    else:
        station_ids = [int(s["id"]) for s in load_active_stations()]

    for sid in station_ids:
        res = train_and_gate_station(
            station_id=sid, horizon_hours=args.horizon, n_splits=args.splits
        )
        m = res["winner"]["metrics"]
        c = res["winner"]["conformal"]
        print(f"\n=== [{sid}] {res['version']} ===")
        print("  Candidates (MAE, RMSE):", res["candidates"])
        print(
            f"  Winner={res['winner']['model_name']} | MAE={m['mae']} "
            f"| Naive={m['baseline_mae']} | MASE={m['mase']} "
            f"| q90_log={c['q90_live']:.4f} "
            f"(rolling_log {c['window_hours']}h, "
            f"F4_cov={c['final_fold_coverage']*100:.1f}%, "
            f"cal_n={c['live_cal_samples']})"
        )
        print(f"  Promoted={res['promoted']} | {res['reason']}")
        print(f"  Artifact={res['artifact_path']}")


if __name__ == "__main__":
    main()