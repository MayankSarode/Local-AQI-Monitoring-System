const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";

export interface Station {
  id: number;
  pm25_sensor_id: number;
  name: string;
  city: string;
  latitude: number;
  longitude: number;
  is_active: boolean;
}

export interface ForecastPoint {
  station_id: number;
  city: string;
  horizon_hours: number;
  origin_at: string;
  target_at: string;
  predicted_pm25: number;
  lower_90: number;
  upper_90: number;
  conformal_q90: number;
  conformal_method: string;
  aqi_category: string;
  model_name: string;
  model_version: string;
  logged_id: number | null;
  lower_50?: number | null;
  upper_50?: number | null;
  lower_20?: number | null;
  upper_20?: number | null;
}

export interface ReadingPoint {
  recorded_at: string;
  pm25: number;
}

export interface FeatureDrift {
  psi: number;
  status: string;
  ks_stat: number;
  ks_p_value: number;
  ks_drifted: boolean;
  ref_median: number;
  cur_median: number;
}

export interface DriftResponse {
  station_id: number;
  city: string;
  model_version: string;
  drift: {
    overall_status: string;
    distribution_status: string;
    quality_status: string;
    window_start: string;
    window_end: string;
    features: Record<string, FeatureDrift>;
    performance: { status: string; n_matched: number; rolling_mae?: number; error_ratio?: number };
    quality: { coverage_pct: number; negative_count: number; flatline_hours: number; gaps_ge_threshold: number };
  };
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`HTTP ${res.status}: ${text}`);
  }
  return res.json() as Promise<T>;
}

export interface ModelVersion {
  version: string;
  model_name: string;
  horizon_hours: number;
  mae: number;
  baseline_mae: number;
  conformal_q90: number;
  is_active: boolean;
}

export interface ForecastHistoryItem {
  id: number;
  station_id: number;
  horizon_hours: number;
  origin_at: string;
  target_at: string;
  predicted_pm25: number;
  lower_90: number;
  upper_90: number;
  actual_pm25: number | null;
  abs_error: number | null;
  within_band: boolean | null;
  predicted_aqi_category: string;
  actual_aqi_category: string | null;
  model_version: string | null;
}

export interface ForecastHistoryResponse {
  station_id: number;
  total_logged: number;
  matched_count: number;
  pending_count: number;
  live_mae: number | null;
  band_coverage_pct: number | null;
  items: ForecastHistoryItem[];
}

export const api = {

    getStations: () => fetchJson<Station[]>(`${API_BASE}/api/v1/stations/`),
    getForecast: (stationId: number, horizon = 24) =>
        fetchJson<ForecastPoint>(
        `${API_BASE}/api/v1/forecasts/${stationId}?horizon_hours=${horizon}&log=false`
        ),
    getReadings: (stationId: number, hours = 168) =>
        fetchJson<{ station_id: number; city: string; readings: ReadingPoint[] }>(
        `${API_BASE}/api/v1/stations/${stationId}/readings?hours=${hours}`
        ),
    getDrift: (stationId: number, recentDays = 14) =>
        fetchJson<DriftResponse>(
        `${API_BASE}/api/v1/monitoring/${stationId}/drift?recent_days=${recentDays}`
        ),
    getForecastHistory: (stationId: number, limit = 30) =>
        fetchJson<ForecastHistoryResponse>(
        `${API_BASE}/api/v1/forecasts/${stationId}/history?limit=${limit}`
        ),
    login: (username: string, password: string) =>
    fetchJson<{ access_token: string; token_type: string }>(
      `${API_BASE}/api/v1/admin/login`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username, password }),
      }
    ),
  listModels: (stationId: number, token: string) =>
    fetchJson<ModelVersion[]>(`${API_BASE}/api/v1/admin/models/${stationId}`, {
      headers: { Authorization: `Bearer ${token}` },
    }),
  triggerRetrain: (stationId: number, token: string, horizon = 24) =>
    fetchJson<{ status: string; station_id: number; horizon_hours: number }>(
      `${API_BASE}/api/v1/admin/retrain/${stationId}?horizon_hours=${horizon}`,
      {
        method: "POST",
        headers: { Authorization: `Bearer ${token}` },
      }
    ),
  activateModel: (stationId: number, version: string, token: string) =>
    fetchJson<{ station_id: number; active_version: string }>(
      `${API_BASE}/api/v1/admin/models/${stationId}/${version}/activate`,
      {
        method: "POST",
        headers: { Authorization: `Bearer ${token}` },
      }
    ),

};