import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ForecastHistoryResponse } from "../api";

interface Props {
  history: ForecastHistoryResponse | null;
}

interface Point {
  ts: number;
  label: string;
  predicted: number;
  actual?: number | null;
  band20: [number, number];
}

function fmtShort(ts: number): string {
  return new Date(ts).toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export default function AdminForecastComparisonChart({ history }: Props) {
  if (!history || history.items.length === 0) {
    return (
      <div className="rounded-xl border border-amber-500/30 bg-slate-900/70 p-4 text-sm text-slate-400">
        No logged forecasts available yet for trend comparison.
      </div>
    );
  }

  // Sort chronologically left-to-right and deduplicate by target_at timestamp
  const byTs = new Map<number, Point>();
  for (const item of history.items) {
    const ts = new Date(item.target_at).getTime();
    byTs.set(ts, {
      ts,
      label: fmtShort(ts),
      predicted: item.predicted_pm25,
      actual: item.actual_pm25 ?? null,
      band20: [item.lower_90, item.upper_90],
    });
  }
  const data = Array.from(byTs.values()).sort((a, b) => a.ts - b.ts);

  const maxData = data.reduce(
    (acc, p) => Math.max(acc, p.predicted, p.actual ?? 0, p.band20[1]),
    100
  );
  const yMax = Math.ceil((maxData * 1.1) / 20) * 20;

  return (
    <div className="rounded-xl border border-amber-500/30 bg-slate-900/70 p-3 sm:p-4">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 mb-3">
        <div>
          <h2 className="text-sm sm:text-base font-semibold flex items-center gap-2">
            Predicted vs. Actual Trend
            <span className="rounded bg-amber-500/20 px-2 py-0.5 text-[10px] font-semibold uppercase text-amber-300">
              Admin Only
            </span>
          </h2>
          <p className="text-[11px] sm:text-xs text-slate-400">
            Compares logged 24h forecasts and 20% intervals against matured PM2.5 actuals
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] sm:text-xs text-slate-300">
          <span className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-sky-400" />
            Actual PM2.5
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-amber-400" />
            Predicted + 20% Band
          </span>
        </div>
      </div>

      <div className="h-60 sm:h-72 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={data} margin={{ top: 10, right: 8, bottom: 0, left: -4 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
            <XAxis
              dataKey="ts"
              type="number"
              domain={["dataMin", "dataMax"]}
              minTickGap={28}
              tickFormatter={(val) =>
                new Date(val).toLocaleDateString(undefined, {
                  month: "short",
                  day: "numeric",
                })
              }
              stroke="#64748b"
              fontSize={11}
            />
            <YAxis domain={[0, yMax]} width={42} stroke="#64748b" fontSize={11} />
            <Tooltip
              contentStyle={{
                backgroundColor: "#0f172a",
                border: "1px solid #334155",
                borderRadius: "8px",
                fontSize: "12px",
              }}
              labelFormatter={(ts) => fmtShort(Number(ts))}
              formatter={(value, name) => {
                if (name === "band20" && Array.isArray(value)) {
                  return [`${value[0]} – ${value[1]} µg/m³`, "20% Band"];
                }
                if (name === "actual") return [`${value} µg/m³`, "Actual PM2.5"];
                if (name === "predicted") return [`${value} µg/m³`, "Predicted PM2.5"];
                return [String(value), String(name)];
              }}
            />
            <Area
              type="monotone"
              dataKey="band20"
              fill="rgba(251, 191, 36, 0.22)"
              stroke="none"
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="actual"
              stroke="#38bdf8"
              strokeWidth={2}
              dot={{ r: 3, fill: "#38bdf8" }}
              connectNulls
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="predicted"
              stroke="#fbbf24"
              strokeWidth={2}
              strokeDasharray="5 4"
              dot={{ r: 3, fill: "#fbbf24" }}
              isAnimationActive={false}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}