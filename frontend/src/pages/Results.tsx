import Waterfall from "../components/Waterfall";
import { Card, Disclaimer, pct } from "../components/ui";
import type { PredictResponse } from "../types";

export default function Results({ r }: { r: PredictResponse | null }) {
  if (!r) return <p className="text-sm text-slate-600">Run an analysis on the Prediction page first.</p>;
  const flagged = r.uncertainty.level === "elevated";
  return (
    <div className="space-y-4">
      <Disclaimer />
      <Card title="Model output (research prototype)">
        <p className="text-2xl font-semibold text-navy-900">Model classification: {r.predicted_class}</p>
        <p className="mt-1 text-sm text-slate-600">This is not a diagnosis. A “benign” output does not rule out cancer and a “malignant” output does not confirm it.</p>
        <div className="mt-3 grid grid-cols-2 gap-3 text-sm">
          <div className="rounded bg-slate-50 p-3">Benign (model estimate)<div className="text-xl font-semibold">{pct(r.probabilities.benign)}</div></div>
          <div className="rounded bg-slate-50 p-3">Malignant (model estimate)<div className="text-xl font-semibold">{pct(r.probabilities.malignant)}</div></div>
        </div>
        <p className="mt-2 text-xs text-slate-600">{r.probability_note} Decision threshold {r.decision_threshold.toFixed(3)} (chosen on training data to favour sensitivity). Model {r.model_version}.</p>
      </Card>
      <Card title="Uncertainty and input checks">
        {flagged ? <ul role="alert" className="list-disc space-y-1 rounded bg-amber-50 p-3 pl-7 text-sm text-amber-900">{r.uncertainty.reasons.map((x) => <li key={x}>{x}</li>)}</ul>
                 : <p className="text-sm">No heuristic flags were raised. This does not guarantee reliability.</p>}
        <p className="mt-3 text-sm" data-testid="conformal">Conformal prediction set ({pct(r.conformal.target_class_coverage, 0)} target per-class coverage): <strong>{r.conformal.prediction_set.length ? r.conformal.prediction_set.join(" and ") : "empty"}</strong></p>
        <p className="mt-1 text-xs text-slate-500">{r.conformal.note}</p>
        <p className="mt-2 text-xs text-slate-500">{r.uncertainty.basis}</p>
      </Card>
      <Card title="Why the model produced this output">
        {r.explanation?.contributions ? (<>
          <Waterfall base={r.explanation.base_value ?? 0} contributions={r.explanation.contributions}
            otherSum={r.explanation.other_features_sum} nOther={r.explanation.n_other_features} />
          <p className="mt-2 text-xs text-slate-600">Units: {r.explanation.units}. {r.explanation.caveat}</p>
        </>) : <p className="text-sm text-slate-600">Explanation unavailable{r.explanation?.unavailable ? `: ${r.explanation.unavailable}` : "."}</p>}
      </Card>
    </div>
  );
}
