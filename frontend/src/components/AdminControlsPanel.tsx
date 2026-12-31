import { useEffect, useState } from "react";
import { api, type ModelVersion } from "../api";

interface Props {
  stationId: number | null;
  simulated: boolean;
  token: string | null;
  onTokenChange: (token: string | null) => void;
  onToggleSimulate: () => void;
  onModelChanged: () => void;
}

export default function AdminControlsPanel({
  stationId,
  simulated,
  token,
  onTokenChange,
  onToggleSimulate,
  onModelChanged,
}: Props) {
  const [username, setUsername] = useState("admin");
  const [password, setPassword] = useState("");
  const [models, setModels] = useState<ModelVersion[]>([]);
  const [message, setMessage] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const loadModels = (sid: number, jwt: string) => {
    api
      .listModels(sid, jwt)
      .then(setModels)
      .catch((err) => setMessage(`Error loading models: ${err.message}`));
  };

  useEffect(() => {
    if (token && stationId !== null) {
      loadModels(stationId, token);
    }
  }, [token, stationId]);

  const handleLogin = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setMessage(null);
    try {
      const res = await api.login(username, password);
      onTokenChange(res.access_token);
      setPassword("");
      setMessage("Authenticated as admin.");
    } catch (err) {
      setMessage(`Login failed: ${(err as Error).message}`);
    } finally {
      setBusy(false);
    }
  };

  const handleRetrain = async () => {
    if (!token || stationId === null) return;
    setBusy(true);
    setMessage(null);
    try {
      const res = await api.triggerRetrain(stationId, token, 24);
      setMessage(`Retrain ${res.status} for station ${res.station_id} (${res.horizon_hours}h).`);
    } catch (err) {
      setMessage(`Retrain failed: ${(err as Error).message}`);
    } finally {
      setBusy(false);
    }
  };

  const handleActivate = async (version: string) => {
    if (!token || stationId === null) return;
    setBusy(true);
    setMessage(null);
    try {
      const res = await api.activateModel(stationId, version, token);
      setMessage(`Activated ${res.active_version}. Cache invalidated.`);
      loadModels(stationId, token);
      onModelChanged();
    } catch (err) {
      setMessage(`Rollback failed: ${(err as Error).message}`);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-semibold">Operations &amp; Demo Controls</h2>
          <p className="text-xs text-slate-400">
            Simulate drift alerts locally, or sign in with JWT to retrain &amp; roll back models
          </p>
        </div>
        <button
          type="button"
          onClick={onToggleSimulate}
          className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
            simulated
              ? "border-rose-500/50 bg-rose-500/20 text-rose-300"
              : "border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700"
          }`}
        >
          {simulated ? "Clear Simulated Drift" : "Simulate Drift"}
        </button>
      </div>

      {message && (
        <div className="rounded-lg border border-sky-500/30 bg-sky-500/10 px-3 py-2 text-xs text-sky-200">
          {message}
        </div>
      )}

      {!token ? (
        <form onSubmit={handleLogin} className="flex flex-wrap items-end gap-2">
          <label className="text-xs text-slate-400">
            Username
            <input
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              className="mt-1 block rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100"
            />
          </label>
          <label className="text-xs text-slate-400">
            Password
            <input
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="ADMIN_PASSWORD"
              className="mt-1 block rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100"
            />
          </label>
          <button
            type="submit"
            disabled={busy}
            className="rounded-lg bg-sky-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-sky-500 disabled:opacity-50"
          >
            Admin Login
          </button>
        </form>
      ) : (
        <div className="space-y-3">
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={busy || stationId === null}
              onClick={handleRetrain}
              className="rounded-lg bg-amber-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-amber-500 disabled:opacity-50"
            >
              Trigger Retrain (24h)
            </button>
            <button
              type="button"
              onClick={() => stationId !== null && loadModels(stationId, token)}
              className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs text-slate-200 hover:bg-slate-700"
            >
              Refresh Models
            </button>
            <button
              type="button"
              onClick={() => {
                onTokenChange(null);
                setModels([]);
                setMessage("Signed out.");
              }}
              className="ml-auto text-xs text-slate-400 hover:text-slate-200"
            >
              Sign out
            </button>
          </div>

          <div className="max-h-48 overflow-y-auto rounded-lg border border-slate-800">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-950 text-slate-400 uppercase">
                <tr>
                  <th className="px-3 py-2">Version</th>
                  <th className="px-3 py-2">MAE</th>
                  <th className="px-3 py-2">q90</th>
                  <th className="px-3 py-2 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {models.map((m) => (
                  <tr key={m.version}>
                    <td className="px-3 py-2 font-mono text-[11px]">{m.version}</td>
                    <td className="px-3 py-2 font-mono">{m.mae.toFixed(2)}</td>
                    <td className="px-3 py-2 font-mono">±{m.conformal_q90.toFixed(1)}</td>
                    <td className="px-3 py-2 text-right">
                      {m.is_active ? (
                        <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 text-[10px] font-medium text-emerald-400">
                          Active
                        </span>
                      ) : (
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() => handleActivate(m.version)}
                          className="text-sky-400 hover:text-sky-300 font-medium"
                        >
                          Activate
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}