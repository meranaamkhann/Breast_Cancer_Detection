import { pct } from "./ui";
import type { PredictResponse } from "../types";

export const SHORT_DISCLAIMER = "Educational and research prototype. Not validated for clinical use; must not be used to diagnose, rule out, or make treatment decisions about breast cancer.";

export default function ResultPanel({ r, loading, error }: { r: PredictResponse | null; loading: boolean; error: string | null }) {
  const malignant = r?.predicted_class === "malignant";
  return (
    <aside aria-live="polite" className="rounded-xl bg-gradient-to-b from-navy-800 to-navy-900 p-5 text-white shadow-lg">
      <h2 className="text-xl font-semibold">Model output</h2>
      <p className="text-xs text-slate-300">Research prototype · not a diagnosis</p>
      {error && <p role="alert" className="mt-3 rounded bg-red-100 p-2 text-sm text-red-900">{error}</p>}
      {!r && !error && <p className="mt-4 text-sm text-slate-300">{loading ? "Analysing…" : "Adjust the measurements to see the model output."}</p>}
      {r && (<div className={loading ? "opacity-60 transition-opacity" : "transition-opacity"}>
        <p className="mt-4 text-sm text-slate-300">The model classifies this measurement set as</p>
        <p data-testid="class" className={`mt-1 inline-block rounded-full px-4 py-1 text-sm font-semibold ${malignant ? "bg-rose-500 text-white" : "bg-teal-500 text-white"}`}>
          {r.predicted_class}
        </p>
        {(["benign", "malignant"] as const).map((k) => (
          <div key={k} className="mt-4">
            <div className="flex justify-between text-sm"><span>Model estimate: {k}</span><span data-testid={`p-${k}`} className="tabular-nums">{pct(r.probabilities[k])}</span></div>
            <div className="mt-1 h-2 rounded bg-white/15"><div className={`h-2 rounded ${k === "malignant" ? "bg-rose-400" : "bg-teal-400"}`} style={{ width: `${r.probabilities[k] * 100}%` }} /></div>
          </div>))}
        <p className="mt-2 text-[11px] text-slate-300">Decision threshold {r.decision_threshold.toFixed(3)} (set on training data to favour sensitivity). {r.probability_note}</p>
        <div className="mt-4 rounded-md bg-white/10 p-3 text-sm">
          <p data-testid="conformal">Conformal set ({pct(r.conformal.target_class_coverage, 0)} target per class): <strong>{r.conformal.prediction_set.length ? r.conformal.prediction_set.join(" + ") : "empty"}</strong></p>
          {r.uncertainty.reasons.length > 0
            ? <ul data-testid="flags" className="mt-2 list-disc space-y-1 pl-5 text-amber-200">{r.uncertainty.reasons.map((x) => <li key={x}>{x}</li>)}</ul>
            : <p className="mt-2 text-xs text-slate-300">No heuristic flags raised. This does not guarantee reliability.</p>}
        </div>
        <p className="mt-3 text-[11px] text-slate-400">A “benign” output does not rule out cancer; a “malignant” output does not confirm it. Model {r.model_version}.</p>
      </div>)}
      <div role="note" className="mt-4 rounded-md border border-amber-300/60 bg-amber-50 p-2 text-[11px] leading-snug text-amber-900">{SHORT_DISCLAIMER}</div>
    </aside>
  );
}
