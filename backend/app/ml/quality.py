import pandas as pd

MAX_REASONABLE_PM25 = 1000.0  # Warn-only upper bound (Delhi winters can spike high)


def detect_flatline_mask(pm25: pd.Series, min_run_hours: int = 6) -> pd.Series:
    """True on rows inside a constant non-NaN hourly run of length >= min_run_hours."""
    if pm25.empty:
        return pd.Series(dtype=bool, index=pm25.index)
    valid = pm25.notna()
    group_id = pm25.ne(pm25.shift(1)).cumsum()
    run_lengths = valid.groupby(group_id).transform("sum")
    return valid & (run_lengths >= min_run_hours)


def find_flatline_runs(pm25: pd.Series, min_run_hours: int = 6) -> list[dict]:
    mask = detect_flatline_mask(pm25, min_run_hours=min_run_hours)
    if not mask.any():
        return []
    group_id = pm25.ne(pm25.shift(1)).cumsum()
    runs: list[dict] = []
    for _, chunk in pm25[mask].groupby(group_id[mask]):
        runs.append(
            {
                "start": chunk.index[0].isoformat(),
                "end": chunk.index[-1].isoformat(),
                "hours": int(len(chunk)),
                "stuck_value": float(chunk.iloc[0]),
            }
        )
    runs.sort(key=lambda r: r["hours"], reverse=True)
    return runs


def find_missing_gaps(pm25: pd.Series, min_gap_hours: int = 1) -> list[dict]:
    """Find missing-hour stretches strictly within the observed [first, last] span."""
    valid_idx = pm25.dropna().index
    if valid_idx.empty:
        return []
    obs = pm25.loc[valid_idx.min() : valid_idx.max()]
    is_missing = obs.isna()
    if not is_missing.any():
        return []
    run_id = is_missing.ne(is_missing.shift(1)).cumsum()
    gaps: list[dict] = []
    for _, chunk in obs[is_missing].groupby(run_id[is_missing]):
        hours = int(len(chunk))
        if hours >= min_gap_hours:
            gaps.append(
                {
                    "start": chunk.index[0].isoformat(),
                    "end": chunk.index[-1].isoformat(),
                    "missing_hours": hours,
                }
            )
    gaps.sort(key=lambda g: g["missing_hours"], reverse=True)
    return gaps


def clean_pm25_series(
    pm25: pd.Series,
    min_flatline_hours: int = 6,
    max_ffill_hours: int = 3,
) -> tuple[pd.Series, pd.Series]:
    """Return (pm25_target, pm25_causal).

    - pm25_target: non-positive values (<= 0) and flatlines set to NaN, NO gap filling (for targets).
    - pm25_causal: same cleanup, then forward-filled up to max_ffill_hours (past-only).
    """
    neg_mask = pm25 <= 0
    flat_mask = detect_flatline_mask(pm25, min_run_hours=min_flatline_hours)
    pm25_target = pm25.mask(neg_mask | flat_mask)
    pm25_causal = pm25_target.ffill(limit=max_ffill_hours)
    return pm25_target, pm25_causal


def run_quality_report(
    station_id: int,
    df: pd.DataFrame,
    min_flatline_hours: int = 6,
    min_gap_hours: int = 24,
) -> dict:
    pm25 = df["pm25"]
    valid_idx = pm25.dropna().index
    if valid_idx.empty:
        return {"station_id": station_id, "raw_non_null": 0}

    obs_start, obs_end = valid_idx.min(), valid_idx.max()
    obs = pm25.loc[obs_start:obs_end]
    neg_rows = obs[obs <= 0]
    high_rows = obs[obs > MAX_REASONABLE_PM25]
    flat_runs = find_flatline_runs(obs, min_run_hours=min_flatline_hours)
    gaps = find_missing_gaps(pm25, min_gap_hours=min_gap_hours)

    span_hours = int(len(obs))
    raw_non_null = int(obs.notna().sum())

    return {
        "station_id": station_id,
        "obs_start": obs_start.isoformat(),
        "obs_end": obs_end.isoformat(),
        "span_hours": span_hours,
        "raw_non_null": raw_non_null,
        "coverage_pct": round(100.0 * raw_non_null / span_hours, 2),
        "negative_count": int(len(neg_rows)),
        "negative_examples": [
            {"recorded_at": ts.isoformat(), "pm25": float(v)}
            for ts, v in neg_rows.head(5).items()
        ],
        "extreme_high_count": int(len(high_rows)),
        "flatline_hours": int(sum(r["hours"] for r in flat_runs)),
        "flatline_run_count": len(flat_runs),
        "top_flatline_runs": flat_runs[:3],
        "gaps_ge_threshold": len(gaps),
        "top_gaps": gaps[:3],
    }