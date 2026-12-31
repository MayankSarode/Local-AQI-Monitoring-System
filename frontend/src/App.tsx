import { useEffect, useState } from "react";
import { ChevronDown, ChevronUp } from "lucide-react";
import {
  api,
  type DriftResponse,
  type ForecastHistoryResponse,
  type ForecastPoint,
  type ReadingPoint,
  type Station,
} from "./api";
import ForecastHistoryPanel from "./components/ForecastHistoryPanel";
import ForecastChart from "./components/ForecastChart";
import DriftHealthPanel from "./components/DriftHealthPanel";
import AdminForecastComparisonChart from "./components/AdminForecastComparisonChart"
import AdminControlsPanel from "./components/AdminControlsPanel";

const CATEGORY_STYLES: Record<string, string> = {
  Good: "bg-emerald-500/15 text-emerald-400 border-emerald-500/30",
  Satisfactory: "bg-lime-500/15 text-lime-400 border-lime-500/30",
  Moderate: "bg-amber-500/15 text-amber-400 border-amber-500/30",
  Poor: "bg-orange-500/15 text-orange-400 border-orange-500/30",
  "Very Poor": "bg-rose-500/15 text-rose-400 border-rose-500/30",
  Severe: "bg-red-700/20 text-red-400 border-red-600/40",
};

export default function App() {
  const [stations, setStations] = useState<Station[]>([]);
  const [stationId, setStationId] = useState<number | null>(null);
  const [forecast, setForecast] = useState<ForecastPoint | null>(null);
  const [readings, setReadings] = useState<ReadingPoint[]>([]);
  const [drift, setDrift] = useState<DriftResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [simulatedDrift, setSimulatedDrift] = useState(false);
  const [refreshTick, setRefreshTick] = useState(0);
  const [showAdminMobile, setShowAdminMobile] = useState(false);
  const [history, setHistory] = useState<ForecastHistoryResponse | null>(null);
  const [adminToken, setAdminToken] = useState<string | null>(null);

  useEffect(() => {
    api
      .getStations()
      .then((list) => {
        setStations(list);
        if (list.length > 0) setStationId(list[0].id);
      })
      .catch((err) => setError(err.message));
  }, []);

  useEffect(() => {
    if (stationId === null) return;
    setLoading(true);
    setError(null);
    Promise.all([
      api.getForecast(stationId, 24),
      api.getReadings(stationId, 168),
      api.getDrift(stationId, 14),
      api.getForecastHistory(stationId, 30),
    ])
      .then(([fc, rd, dr, hist]) => {
        setForecast(fc);
        setReadings(rd.readings);
        setDrift(dr);
        setHistory(hist);
      })
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false));
  }, [stationId, refreshTick]);

  const badgeClass =
    (forecast && CATEGORY_STYLES[forecast.aqi_category]) ??
    "bg-slate-800 text-slate-300 border-slate-700";

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 p-4 sm:p-6">
      <div className="max-w-6xl mx-auto space-y-4 sm:space-y-6">
        <header className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 border-b border-slate-800 pb-4">
          <div className="min-w-0">
            <h1 className="text-xl sm:text-2xl font-semibold tracking-tight">
              AQI Early-Warning Dashboard
            </h1>
            <p className="text-xs sm:text-sm text-slate-400 mt-0.5">
              Live PM2.5 forecasting, conformal 90% intervals, and drift monitoring
            </p>
          </div>
          <select
            aria-label="Select monitoring station"
            value={stationId ?? ""}
            onChange={(e) => setStationId(Number(e.target.value))}
            className="w-full sm:w-auto bg-slate-900 border border-slate-700 rounded-lg px-3 py-2.5 sm:py-2 text-base sm:text-sm focus:outline-none focus:ring-2 focus:ring-sky-500"
          >
            {stations.map((s) => (
              <option key={s.id} value={s.id}>
                {s.city} — {s.name} ({s.id})
              </option>
            ))}
          </select>
        </header>

        {error && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 sm:p-4 text-xs sm:text-sm text-rose-300">
            API Error: {error}
          </div>
        )}

        <section className="grid grid-cols-2 lg:grid-cols-4 gap-3 sm:gap-4">
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3 sm:p-4">
            <p className="text-[11px] sm:text-xs text-slate-400 uppercase">
              24h Predicted PM2.5
            </p>
            <p className="mt-1.5 sm:mt-2 text-2xl sm:text-3xl font-bold leading-tight">
              {loading || !forecast ? "—" : `${forecast.predicted_pm25}`}
              {!loading && forecast && (
                <span className="ml-1 text-xs sm:text-sm font-normal text-slate-400">
                  µg/m³
                </span>
              )}
            </p>
            {forecast && (
              <>
                <span
                  className={`mt-2 inline-block rounded-full border px-2 py-0.5 text-[11px] sm:text-xs ${badgeClass}`}
                >
                  {forecast.aqi_category}
                </span>
                <p className="mt-1.5 text-[11px] sm:text-xs text-slate-400 leading-snug">
                  Target: {new Date(forecast.target_at).toLocaleString(undefined, {
                    month: "short",
                    day: "numeric",
                    hour: "2-digit",
                    minute: "2-digit",
                  })}
                </p>
              </>
            )}
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3 sm:p-4">
            <p className="text-[11px] sm:text-xs text-slate-400 uppercase">
              90% Conformal Band
            </p>
            <p className="mt-1.5 sm:mt-2 text-base sm:text-xl font-semibold break-words">
              {loading || !forecast
                ? "—"
                : `[${forecast.lower_90}, ${forecast.upper_90}]`}
            </p>
            <p className="mt-1 text-[11px] sm:text-xs text-slate-400 truncate">
              {forecast
                ? `q90=${forecast.conformal_q90} (${forecast.conformal_method})`
                : ""}
            </p>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3 sm:p-4">
            <p className="text-[11px] sm:text-xs text-slate-400 uppercase">
              Active Model
            </p>
            <p className="mt-1.5 sm:mt-2 text-sm sm:text-lg font-semibold truncate">
              {loading || !forecast ? "—" : forecast.model_name}
            </p>
            <p className="mt-1 text-[11px] sm:text-xs text-slate-400 truncate">
              {forecast ? forecast.model_version : ""}
            </p>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3 sm:p-4">
            <p className="text-[11px] sm:text-xs text-slate-400 uppercase">
              Drift Status
            </p>
            <p className="mt-1.5 sm:mt-2 text-base sm:text-xl font-semibold uppercase">
              {loading || !drift
                ? "—"
                : simulatedDrift
                  ? "DRIFT (SIM)"
                  : drift.drift.overall_status}
            </p>
            <p className="mt-1 text-[11px] sm:text-xs text-slate-400">
              {readings.length} history pts
            </p>
          </div>
        </section>

        <ForecastChart readings={readings} forecast={loading ? null : forecast} />
        <ForecastHistoryPanel history={history} loading={loading} />
        {adminToken && (
          <AdminForecastComparisonChart history={loading ? null : history} />
        )}

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <DriftHealthPanel
            drift={loading ? null : drift}
            simulated={simulatedDrift}
          />

          <div className="space-y-2">
            <button
              type="button"
              onClick={() => setShowAdminMobile((v) => !v)}
              className="lg:hidden w-full flex items-center justify-between rounded-xl border border-slate-800 bg-slate-900/70 px-4 py-3 text-sm font-medium text-slate-200 active:bg-slate-800"
            >
              <span>Admin Controls &amp; Drift Simulation</span>
              {showAdminMobile ? (
                <ChevronUp className="h-4 w-4 text-slate-400" />
              ) : (
                <ChevronDown className="h-4 w-4 text-slate-400" />
              )}
            </button>

            <div className={showAdminMobile ? "block" : "hidden lg:block"}>
              <AdminControlsPanel
                stationId={stationId}
                simulated={simulatedDrift}
                token={adminToken}
                onTokenChange={setAdminToken}
                onToggleSimulate={() => setSimulatedDrift((v) => !v)}
                onModelChanged={() => setRefreshTick((t) => t + 1)}
              />
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}