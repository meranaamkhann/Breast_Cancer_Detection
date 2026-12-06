import { BASE } from "../lib/features";
import { AXIS_LABEL } from "../lib/ranges";

export interface RadarSeries { name: string; color: string; values: number[] }

export default function Radar({ series }: { series: RadarSeries[] }) {
  const C = 190, R = 118, n = BASE.length;
  const pt = (i: number, v: number) => {
    const a = -Math.PI / 2 + (i * 2 * Math.PI) / n;
    return [C + Math.cos(a) * R * v, C + Math.sin(a) * R * v] as const;
  };
  return (
    <figure className="m-0">
      <svg viewBox={`0 0 ${C * 2} ${C * 2}`} role="img" aria-label="Radar chart of normalised measurements" className="mx-auto w-full max-w-md">
        {[0.2, 0.4, 0.6, 0.8, 1].map((r) => (
          <polygon key={r} points={BASE.map((_, i) => pt(i, r).join(",")).join(" ")} fill="none" stroke="#cbd5e1" strokeWidth={0.8} />
        ))}
        {BASE.map((b, i) => {
          const [x, y] = pt(i, 1), [lx, ly] = pt(i, 1.17);
          const anchor = Math.abs(lx - C) < 8 ? "middle" : lx > C ? "start" : "end";
          return (<g key={b}>
            <line x1={C} y1={C} x2={x} y2={y} stroke="#cbd5e1" strokeWidth={0.8} />
            <text x={lx} y={ly + 3} fontSize="10" textAnchor={anchor} fill="#334155">{AXIS_LABEL(b)}</text>
          </g>);
        })}
        {series.map((s) => (
          <polygon key={s.name} data-testid={`radar-${s.name}`} points={s.values.map((v, i) => pt(i, v).join(",")).join(" ")}
            fill={s.color} fillOpacity={0.22} stroke={s.color} strokeWidth={2} strokeLinejoin="round" />
        ))}
      </svg>
      <figcaption className="mt-2 flex flex-wrap justify-center gap-4 text-xs text-slate-700">
        {series.map((s) => (<span key={s.name} className="inline-flex items-center gap-1.5">
          <span className="inline-block h-2.5 w-4 rounded-sm" style={{ background: s.color }} />{s.name}</span>))}
      </figcaption>
      <p className="mt-1 text-center text-[11px] text-slate-500">Each value ÷ the training-set maximum of that feature (0–1, clipped). Display scaling only — not what the model sees.</p>
    </figure>
  );
}
