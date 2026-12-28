import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ForecastPoint, ReadingPoint } from "../api";

interface ChartPoint {
  ts: number;
  label: string;
  actual?: number;
  forecast?: number;
  band?: [number, number];
}

interface Props {
  readings: ReadingPoint[];
  forecast: ForecastPoint | null;
}

const AQI_ZONES = [
  { y1: 0, y2: 30, fill: "rgba(16, 185, 129, 0.08)", label: "Good" },
  { y1: 30, y2: 60, fill: "rgba(132, 204, 22, 0.08)", label: "Satisfactory" },
  { y1: 60, y2: 90, fill: "rgba(245, 158, 11, 0.08)", label: "Moderate" },
  { y1: 90, y2: 120, fill: "rgba(249, 115, 22, 0.08)", label: "Poor" },
  { y1: 120, y2: 250, fill: "rgba(239, 68, 68, 0.08)", label: "Very Poor" },
  { y1: 250, y2: 600, fill: "rgba(153, 27, 27, 0.12)", label: "Severe" },
];

function fmtShort(ts: number): string {
  return new Date(ts).toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export default function ForecastChart({ readings, forecast }: Props) {
  const data: ChartPoint[] = readings.map((r) => {
    const ts = new Date(r.recorded_at).getTime();
    return {
      ts,
      label: fmtShort(ts),
      actual: r.pm25,
    };
  });

  if (forecast) {
    const originTs = new Date(forecast.origin_at).getTime();
    const targetTs = new Date(forecast.target_at).getTime();
    const lastActual = data.length > 0 ? data[data.length - 1] : null;

    if (lastActual && lastActual.actual !== undefined) {
      lastActual.forecast = lastActual.actual;
      lastActual.band = [lastActual.actual, lastActual.actual];
    } else {
      data.push({
        ts: originTs,
        label: fmtShort(originTs),
        forecast: forecast.predicted_pm25,
        band: [forecast.lower_90, forecast.upper_90],
      });
    }

    data.push({
      ts: targetTs,
      label: fmtShort(targetTs),
      forecast: forecast.predicted_pm25,
      band: [forecast.lower_90, forecast.upper_90],
    });
  }

  const maxData = data.reduce((acc, p) => {
    const bHigh = p.band ? p.band[1] : 0;
    return Math.max(acc, p.actual ?? 0, p.forecast ?? 0, bHigh);
  }, 100);
  const yMax = Math.ceil((maxData * 1.1) / 20) * 20;

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
        <div>
          <h2 className="text-base font-semibold">
            PM2.5 History &amp; 24h Forecast
          </h2>
          <p className="text-xs text-slate-400">
            Shaded background bands show CPCB PM2.5 severity zones; amber band
            shows the 90% conformal interval
          </p>
        </div>
        <div className="flex items-center gap-4 text-xs text-slate-300">
          <span className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-sky-400" />
            Historical PM2.5
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-amber-400" />
            Forecast + 90% Band
          </span>
        </div>
      </div>

      <div className="h-80 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart
            data={data}
            margin={{ top: 10, right: 16, bottom: 0, left: 0 }}
          >
            {AQI_ZONES.filter((z) => z.y1 < yMax).map((z) => (
              <ReferenceArea
                key={z.label}
                y1={z.y1}
                y2={Math.min(z.y2, yMax)}
                fill={z.fill}
              />
            ))}

            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
            <XAxis
              dataKey="ts"
              type="number"
              domain={["dataMin", "dataMax"]}
              tickFormatter={(val) =>
                new Date(val).toLocaleDateString(undefined, {
                  month: "short",
                  day: "numeric",
                })
              }
              stroke="#64748b"
              fontSize={12}
            />
            <YAxis
              domain={[0, yMax]}
              stroke="#64748b"
              fontSize={12}
              unit=" µg"
            />

            <Tooltip
              contentStyle={{
                backgroundColor: "#0f172a",
                border: "1px solid #334155",
                borderRadius: "8px",
                fontSize: "12px",
              }}
              labelFormatter={(ts) => fmtShort(Number(ts))}
              formatter={(value, name) => {
                if (name === "band" && Array.isArray(value)) {
                  return [`${value[0]} – ${value[1]} µg/m³`, "90% Band"];
                }
                if (name === "actual") return [`${value} µg/m³`, "Actual PM2.5"];
                if (name === "forecast") {
                  return [`${value} µg/m³`, "Forecast PM2.5"];
                }
                return [String(value), String(name)];
              }}
            />

            {forecast && (
              <ReferenceLine
                x={new Date(forecast.origin_at).getTime()}
                stroke="#64748b"
                strokeDasharray="4 4"
                label={{
                  value: "Origin",
                  fill: "#94a3b8",
                  fontSize: 11,
                  position: "top",
                }}
              />
            )}

            <Area
              type="monotone"
              dataKey="band"
              fill="rgba(245, 158, 11, 0.22)"
              stroke="none"
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="actual"
              stroke="#38bdf8"
              strokeWidth={2}
              dot={false}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="forecast"
              stroke="#fbbf24"
              strokeWidth={2.5}
              strokeDasharray="6 4"
              dot={{ r: 4, fill: "#fbbf24" }}
              isAnimationActive={false}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}