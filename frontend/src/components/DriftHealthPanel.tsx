import type { DriftResponse } from "../api";

interface Props {
  drift: DriftResponse | null;
  simulated: boolean;
}

const STATUS_BADGE: Record<string, string> = {
  healthy: "bg-emerald-500/15 text-emerald-400 border-emerald-500/30",
  warning: "bg-amber-500/15 text-amber-400 border-amber-500/30",
  drift: "bg-rose-500/15 text-rose-400 border-rose-500/30",
};

function badgeStyle(status?: string): string {
  return STATUS_BADGE[status ?? ""] ?? "bg-slate-800 text-slate-300 border-slate-700";
}

function StatusBadge({ status }: { status: string }) {
  return (
    <span
      className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-medium uppercase ${badgeStyle(
        status
      )}`}
    >
      {status}
    </span>
  );
}

export default function DriftHealthPanel({ drift, simulated }: Props) {
  if (!drift) {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-sm text-slate-400">
        Loading drift &amp; sensor health metrics…
      </div>
    );
  }

  const d = drift.drift;
  const featureEntries = Object.entries(d.features);

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-semibold flex items-center gap-2">
            Drift &amp; Sensor Health
            {simulated && (
              <span className="rounded bg-rose-500/20 px-2 py-0.5 text-[10px] font-semibold uppercase text-rose-300">
                Simulated
              </span>
            )}
          </h2>
          <p className="text-xs text-slate-400">
            Last 14d window · PSI thresholds: &lt;0.10 healthy, 0.10–0.25 warning, ≥0.25 drift
          </p>
        </div>
        <div className="flex items-center gap-2 text-xs">
          <span className="text-slate-400">Overall:</span>
          <StatusBadge status={simulated ? "drift" : d.overall_status} />
          <span className="text-slate-400 ml-2">Sensor:</span>
          <StatusBadge status={d.quality_status} />
        </div>
      </div>

      {/* Feature PSI / KS Table */}
      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead className="border-b border-slate-800 text-slate-400 uppercase">
            <tr>
              <th className="py-2 pr-3">Feature</th>
              <th className="py-2 pr-3">PSI</th>
              <th className="py-2 pr-3">KS Stat</th>
              <th className="py-2 pr-3">Ref → Cur Median</th>
              <th className="py-2">Status</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/60">
            {featureEntries.map(([name, info]) => {
              const psi = simulated && name === "pm25" ? Math.max(info.psi, 0.42) : info.psi;
              const status = simulated && name === "pm25" ? "drift" : info.status;
              const curMed =
                simulated && name === "pm25"
                  ? Number((info.ref_median * 2.1).toFixed(1))
                  : info.cur_median;
              return (
                <tr key={name}>
                  <td className="py-2 pr-3 font-mono text-slate-200">{name}</td>
                  <td className="py-2 pr-3 font-mono">{psi.toFixed(4)}</td>
                  <td className="py-2 pr-3 font-mono">{info.ks_stat.toFixed(3)}</td>
                  <td className="py-2 pr-3 text-slate-300">
                    {info.ref_median} → {curMed}
                  </td>
                  <td className="py-2">
                    <StatusBadge status={status} />
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* Quality & Rolling Error Footer */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-2 border-t border-slate-800 text-xs">
        <div>
          <p className="text-slate-400">Coverage (14d)</p>
          <p className="font-semibold text-slate-100">{d.quality.coverage_pct}%</p>
        </div>
        <div>
          <p className="text-slate-400">Negatives / Flatlines</p>
          <p className="font-semibold text-slate-100">
            {d.quality.negative_count} / {d.quality.flatline_hours}h
          </p>
        </div>
        <div>
          <p className="text-slate-400">Large Gaps</p>
          <p className="font-semibold text-slate-100">{d.quality.gaps_ge_threshold}</p>
        </div>
        <div>
          <p className="text-slate-400">Rolling MAE</p>
          <p className="font-semibold text-slate-100">
            {d.performance.rolling_mae != null
              ? `${d.performance.rolling_mae} (n=${d.performance.n_matched})`
              : `No matched logs (n=${d.performance.n_matched})`}
          </p>
        </div>
      </div>
    </div>
  );
}