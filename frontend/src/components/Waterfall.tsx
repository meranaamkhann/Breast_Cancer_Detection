import type { Contribution } from "../types";

export interface WfRow { label: string; start: number; end: number; kind: "base" | "delta" | "other" | "final" }

/** base + sum(contributions) + other = final model output (additivity of SHAP values). */
export function buildWaterfall(base: number, contribs: Contribution[], otherSum = 0, nOther = 0): WfRow[] {
  const rows: WfRow[] = [{ label: "Baseline (average model output)", start: 0, end: base, kind: "base" }];
  let cum = base;
  for (const c of [...contribs].sort((a, b) => Math.abs(b.shap) - Math.abs(a.shap))) {
    rows.push({ label: `${c.feature} = ${Number(c.value.toPrecision(4))}`, start: cum, end: cum + c.shap, kind: "delta" });
    cum += c.shap;
  }
  if (nOther > 0) { rows.push({ label: `${nOther} other features`, start: cum, end: cum + otherSum, kind: "other" }); cum += otherSum; }
  rows.push({ label: "Model output (malignant probability)", start: 0, end: cum, kind: "final" });
  return rows;
}

export default function Waterfall({ base, contributions, otherSum, nOther }: { base: number; contributions: Contribution[]; otherSum?: number; nOther?: number }) {
  const rows = buildWaterfall(base, contributions, otherSum, nOther);
  const xs = rows.flatMap((r) => [r.start, r.end]);
  const lo = Math.min(0, ...xs), hi = Math.max(1, ...xs), L = 230, W = 560, RH = 22;
  const sx = (v: number) => L + ((v - lo) / (hi - lo)) * (W - L - 10);
  return (
    <svg viewBox={`0 0 ${W} ${rows.length * RH + 24}`} role="img" aria-label="SHAP waterfall plot" className="w-full">
      {rows.map((r, i) => {
        const x1 = sx(Math.min(r.start, r.end)), x2 = sx(Math.max(r.start, r.end)), y = i * RH + 4;
        const fill = r.kind === "base" || r.kind === "final" ? "#12294a" : r.end >= r.start ? "#0f7f7a" : "#64748b";
        return (<g key={i}>
          <text x={L - 6} y={y + 11} fontSize="10" textAnchor="end" fill="#334155">{r.label}</text>
          <rect x={x1} y={y} width={Math.max(1, x2 - x1)} height={14} fill={fill} rx={2} />
          {r.kind !== "base" && r.kind !== "final" && <text x={x2 + 3} y={y + 11} fontSize="9" fill="#475569">{(r.end - r.start >= 0 ? "+" : "") + (r.end - r.start).toFixed(3)}</text>}
        </g>);
      })}
      <text x={L} y={rows.length * RH + 18} fontSize="9" fill="#64748b">Teal = pushes toward malignant, grey = toward benign (probability points; model behaviour, not causation)</text>
    </svg>
  );
}
