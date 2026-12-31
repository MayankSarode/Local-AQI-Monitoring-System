import type { ForecastHistoryResponse } from "../api";

interface Props {
  history: ForecastHistoryResponse | null;
  loading?: boolean;
}

function fmtTime(iso: string): string {
  return new Date(iso).toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function StatusBadge({
  actual,
  withinBand,
}: {
  actual: number | null;
  withinBand: boolean | null;
}) {
  if (actual === null || withinBand === null) {
    return (
      <span className="inline-block rounded-full border border-slate-700 bg-slate-800/70 px-2 py-0.5 text-[10px] font-medium text-slate-300">
        Pending
      </span>
    );
  }
  if (withinBand) {
    return (
      <span className="inline-block rounded-full border border-emerald-500/40 bg-emerald-500/15 px-2 py-0.5 text-[10px] font-medium text-emerald-400">
        In Band
      </span>
    );
  }
  return (
    <span className="inline-block rounded-full border border-rose-500/40 bg-rose-500/15 px-2 py-0.5 text-[10px] font-medium text-rose-400">
      Missed
    </span>
  );
}

export default function ForecastHistoryPanel({ history, loading }: Props) {
  const items = history?.items ?? [];

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3 sm:p-4 space-y-3">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
        <div>
          <h2 className="text-sm sm:text-base font-semibold">
            Forecast History (Predicted vs. Actual)
          </h2>
          <p className="text-[11px] sm:text-xs text-slate-400">
            Compares logged forecasts against matured actual PM2.5 readings
          </p>
        </div>

        {history && (
          <div className="flex flex-wrap gap-2 text-[11px]">
            <span className="rounded-md border border-slate-700 bg-slate-950/60 px-2 py-1 text-slate-300">
              Matched:{" "}
              <strong className="text-slate-100">{history.matched_count}</strong>
              {history.pending_count > 0 && (
                <span className="text-slate-400">
                  {" "}
                  (+{history.pending_count} pending)
                </span>
              )}
            </span>
            <span className="rounded-md border border-slate-700 bg-slate-950/60 px-2 py-1 text-slate-300">
              Live MAE:{" "}
              <strong className="text-slate-100">
                {history.live_mae !== null ? `${history.live_mae} µg/m³` : "—"}
              </strong>
            </span>
            <span className="rounded-md border border-slate-700 bg-slate-950/60 px-2 py-1 text-slate-300">
              20% Cov:{" "}
              <strong className="text-slate-100">
                {history.band_coverage_pct !== null
                  ? `${history.band_coverage_pct}%`
                  : "—"}
              </strong>
            </span>
          </div>
        )}
      </div>

      {loading ? (
        <p className="text-xs text-slate-400 py-6 text-center">
          Loading forecast history…
        </p>
      ) : items.length === 0 ? (
        <p className="text-xs text-slate-400 py-6 text-center">
          No logged forecasts yet for this station. Forecasts issued with{" "}
          <code className="text-slate-300">log=true</code> will appear here.
        </p>
      ) : (
        <>
          {/* Desktop Table */}
          <div className="hidden md:block overflow-x-auto max-h-80 overflow-y-auto">
            <table className="w-full text-left text-xs border-collapse">
              <thead className="sticky top-0 bg-slate-900 text-[11px] uppercase text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-2 pr-3 font-medium">Target Time</th>
                  <th className="py-2 px-3 font-medium">Predicted</th>
                  <th className="py-2 px-3 font-medium">20% Band</th>
                  <th className="py-2 px-3 font-medium">Actual</th>
                  <th className="py-2 px-3 font-medium">Abs Error</th>
                  <th className="py-2 pl-3 font-medium">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {items.map((row) => (
                  <tr key={row.id} className="hover:bg-slate-800/30">
                    <td className="py-2 pr-3 whitespace-nowrap text-slate-200">
                      {fmtTime(row.target_at)}
                    </td>
                    <td className="py-2 px-3 whitespace-nowrap font-medium text-amber-300">
                      {row.predicted_pm25}{" "}
                      <span className="text-[10px] text-slate-400 font-normal">
                        ({row.predicted_aqi_category})
                      </span>
                    </td>
                    <td className="py-2 px-3 whitespace-nowrap text-slate-300">
                      [{row.lower_90}, {row.upper_90}]
                    </td>
                    <td className="py-2 px-3 whitespace-nowrap font-medium text-sky-300">
                      {row.actual_pm25 !== null ? (
                        <>
                          {row.actual_pm25}{" "}
                          <span className="text-[10px] text-slate-400 font-normal">
                            ({row.actual_aqi_category})
                          </span>
                        </>
                      ) : (
                        <span className="text-slate-500">—</span>
                      )}
                    </td>
                    <td className="py-2 px-3 whitespace-nowrap text-slate-200">
                      {row.abs_error !== null ? `${row.abs_error}` : "—"}
                    </td>
                    <td className="py-2 pl-3 whitespace-nowrap">
                      <StatusBadge
                        actual={row.actual_pm25}
                        withinBand={row.within_band}
                      />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Mobile Stacked Cards */}
          <div className="md:hidden space-y-2 max-h-96 overflow-y-auto">
            {items.map((row) => (
              <div
                key={row.id}
                className="rounded-lg border border-slate-800 bg-slate-950/60 p-3 text-xs space-y-1.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-medium text-slate-200">
                    {fmtTime(row.target_at)}
                  </span>
                  <StatusBadge
                    actual={row.actual_pm25}
                    withinBand={row.within_band}
                  />
                </div>
                <div className="grid grid-cols-3 gap-2 text-slate-400">
                  <div>
                    <span className="block text-[10px] uppercase">Pred</span>
                    <span className="text-amber-300 font-medium">
                      {row.predicted_pm25}
                    </span>
                  </div>
                  <div>
                    <span className="block text-[10px] uppercase">Actual</span>
                    <span className="text-sky-300 font-medium">
                      {row.actual_pm25 !== null ? row.actual_pm25 : "—"}
                    </span>
                  </div>
                  <div>
                    <span className="block text-[10px] uppercase">Error</span>
                    <span className="text-slate-200 font-medium">
                      {row.abs_error !== null ? row.abs_error : "—"}
                    </span>
                  </div>
                </div>
                <p className="text-[10px] text-slate-500">
                  20% Band: [{row.lower_90}, {row.upper_90}]
                  {row.model_version ? ` · ${row.model_version}` : ""}
                </p>
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  );
}