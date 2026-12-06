import { useEffect, useState } from "react";

export const DISCLAIMER = "This application is an educational and research prototype. It has not been validated for clinical use and must not be used to diagnose, rule out, or make treatment decisions about breast cancer. Results require interpretation by qualified healthcare professionals.";

export const Disclaimer = () => (
  <div role="note" className="rounded-md border border-amber-300 bg-amber-50 p-3 text-sm text-amber-900">{DISCLAIMER}</div>
);
export const Card = ({ title, children }: { title?: string; children: React.ReactNode }) => (
  <section className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
    {title && <h2 className="mb-3 text-base font-semibold text-navy-900">{title}</h2>}{children}
  </section>
);
export const pct = (x: number | null | undefined, d = 1) => (x == null ? "n/a" : `${(x * 100).toFixed(d)}%`);

export function useLoad<T>(fn: () => Promise<T>) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { fn().then(setData).catch((e) => setError(e.message)); /* eslint-disable-next-line */ }, []);
  return { data, error };
}
export const Status = ({ error, loading }: { error: string | null; loading: boolean }) =>
  error ? <p role="alert" className="rounded bg-red-50 p-3 text-sm text-red-800">Could not load data: {error}</p>
        : loading ? <p className="text-sm text-slate-500">Loading…</p> : null;

/** Minimal SVG line chart for curves computed by the backend (no hard-coded data). */
export function LineChart({ x, y, xl, yl, diagonal }: { x: number[]; y: number[]; xl: string; yl: string; diagonal?: boolean }) {
  const W = 300, H = 260, P = 36;
  const sx = (v: number) => P + v * (W - 2 * P), sy = (v: number) => H - P - v * (H - 2 * P);
  const d = x.map((v, i) => `${i ? "L" : "M"}${sx(v).toFixed(1)},${sy(y[i]).toFixed(1)}`).join(" ");
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${yl} versus ${xl}`} className="w-full max-w-sm">
      <rect x={P} y={P / 2} width={W - 2 * P} height={H - 1.5 * P} fill="none" stroke="#cbd5e1" />
      {diagonal && <line x1={sx(0)} y1={sy(0)} x2={sx(1)} y2={sy(1)} stroke="#94a3b8" strokeDasharray="4" />}
      <path d={d} fill="none" stroke="#0f7f7a" strokeWidth={2} />
      <text x={W / 2} y={H - 6} textAnchor="middle" fontSize="10" fill="#475569">{xl}</text>
      <text x={10} y={H / 2} fontSize="10" fill="#475569" transform={`rotate(-90 10 ${H / 2})`} textAnchor="middle">{yl}</text>
    </svg>
  );
}
export function Bars({ items, signed }: { items: { label: string; value: number }[]; signed?: boolean }) {
  const max = Math.max(...items.map((i) => Math.abs(i.value)), 1e-12);
  return (
    <ul className="space-y-1.5">
      {items.map((i) => (
        <li key={i.label} className="flex items-center gap-2 text-xs">
          <span className="w-36 shrink-0 truncate text-slate-700" title={i.label}>{i.label}</span>
          <div className="relative h-3 flex-1 rounded bg-slate-100">
            <div className={`absolute h-3 rounded ${i.value >= 0 ? "bg-teal-600" : "bg-navy-700"}`}
              style={signed ? { left: i.value >= 0 ? "50%" : `${50 - (Math.abs(i.value) / max) * 50}%`, width: `${(Math.abs(i.value) / max) * 50}%` }
                            : { left: 0, width: `${(Math.abs(i.value) / max) * 100}%` }} />
          </div>
          <span className="w-16 text-right tabular-nums">{i.value.toFixed(4)}</span>
        </li>
      ))}
    </ul>
  );
}

export function TradeoffChart({ rows, chosen }: { rows: { threshold: number; sensitivity: number | null; specificity: number | null }[]; chosen: number }) {
  const W = 320, H = 240, P = 36;
  const sx = (v: number) => P + v * (W - 2 * P), sy = (v: number) => H - P - v * (H - 2 * P);
  const line = (k: "sensitivity" | "specificity") =>
    rows.filter((r) => r[k] != null).map((r, i) => `${i ? "L" : "M"}${sx(r.threshold).toFixed(1)},${sy(r[k] as number).toFixed(1)}`).join(" ");
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Sensitivity and specificity versus threshold" className="w-full max-w-sm">
      <rect x={P} y={P / 2} width={W - 2 * P} height={H - 1.5 * P} fill="none" stroke="#cbd5e1" />
      <path d={line("sensitivity")} fill="none" stroke="#0f7f7a" strokeWidth={2} />
      <path d={line("specificity")} fill="none" stroke="#12294a" strokeWidth={2} strokeDasharray="5 3" />
      <line x1={sx(chosen)} x2={sx(chosen)} y1={P / 2} y2={H - P} stroke="#dc2626" strokeDasharray="2 2" />
      <text x={sx(chosen) + 3} y={P / 2 + 10} fontSize="9" fill="#dc2626">chosen {chosen.toFixed(2)}</text>
      <text x={W / 2} y={H - 6} textAnchor="middle" fontSize="10" fill="#475569">Decision threshold</text>
      <text x={P + 4} y={H - P - 6} fontSize="9" fill="#0f7f7a">— sensitivity</text>
      <text x={P + 80} y={H - P - 6} fontSize="9" fill="#12294a">-- specificity</text>
    </svg>
  );
}
