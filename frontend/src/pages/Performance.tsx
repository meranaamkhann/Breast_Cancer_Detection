import { api } from "../services/api";
import { Card, LineChart, Status, TradeoffChart, pct, useLoad } from "../components/ui";

export default function Performance() {
  const { data: ev, error } = useLoad(api.metrics);
  const ext = useLoad(api.externalValidation);
  const c = ev?.test.at_threshold.confusion;
  return (
    <div className="space-y-4">
      <Status error={error} loading={!ev} />
      {ev && c && (<>
        <div className="grid gap-4 md:grid-cols-3">
          <Card title="ROC curve (test)"><LineChart x={ev.curves.roc.fpr} y={ev.curves.roc.tpr} xl="False positive rate" yl="Sensitivity" diagonal /></Card>
          <Card title="Precision–recall (test)"><LineChart x={ev.curves.pr.recall} y={ev.curves.pr.precision} xl="Recall" yl="Precision" /></Card>
          <Card title="Calibration (test, quantile bins)"><LineChart x={ev.curves.calibration.prob_pred} y={ev.curves.calibration.prob_true} xl="Mean predicted" yl="Observed fraction" diagonal /></Card>
        </div>
        <Card title={`Confusion matrix at threshold ${ev.threshold.value.toFixed(3)}`}>
          <table className="text-sm"><thead><tr><th /><th className="px-3">Pred. benign</th><th className="px-3">Pred. malignant</th></tr></thead><tbody>
            <tr><th className="pr-3 text-left">Actual benign</th><td className="px-3 text-center">{c.tn}</td><td className="px-3 text-center">{c.fp}</td></tr>
            <tr><th className="pr-3 text-left">Actual malignant</th><td className="px-3 text-center font-semibold text-red-700">{c.fn} (false negatives)</td><td className="px-3 text-center">{c.tp}</td></tr>
          </tbody></table>
          <p className="mt-2 text-xs text-slate-600">False negatives (malignant predicted as benign) are the costliest error here: they could delay follow-up. The threshold was chosen on training data to favour sensitivity at the expense of specificity.</p>
        </Card>
        <Card title="Model comparison (nested cross-validation on training data)">
          <div className="overflow-x-auto"><table className="min-w-full text-sm"><thead><tr className="text-left text-xs uppercase text-slate-500"><th>Model</th><th>ROC-AUC</th><th>PR-AUC</th><th>Sensitivity</th><th>Specificity</th><th>Brier</th></tr></thead><tbody>
            {ev.nested_cv.map((r) => (<tr key={r.model} className={r.model === ev.selected_model ? "bg-teal-50 font-medium" : ""}>
              <td>{r.model}{r.model === ev.selected_model ? " ✓" : ""}</td>
              {["roc_auc", "pr_auc", "sensitivity", "specificity", "brier"].map((k) => <td key={k}>{k === "sensitivity" || k === "specificity" ? pct(r.metrics[k].mean) : r.metrics[k].mean.toFixed(3)} ± {r.metrics[k].std.toFixed(3)}</td>)}</tr>))}
          </tbody></table></div>
          <p className="mt-2 text-xs text-slate-600">Selection rule: {ev.selection_rule}</p>
        </Card>
        <Card title="Sensitivity–specificity trade-off (out-of-fold, training data)">
          <TradeoffChart rows={ev.threshold.oof_tradeoff} chosen={ev.threshold.value} />
          <p className="mt-2 text-xs text-slate-600">{ev.threshold.policy}</p>
        </Card>
        <Card title="Conformal prediction: empirical coverage on the held-out test set">
          <p className="text-sm">Target {pct(ev.test.conformal_coverage.target_coverage, 0)} per class. Observed: benign {pct(ev.test.conformal_coverage.coverage_benign)}, malignant {pct(ev.test.conformal_coverage.coverage_malignant)}. Single-class sets {pct(ev.test.conformal_coverage.frac_singleton)}, both-class {pct(ev.test.conformal_coverage.frac_both)}, empty {pct(ev.test.conformal_coverage.frac_empty)}.</p>
          <p className="mt-1 text-xs text-slate-600">Small test set: coverage estimates are noisy. Guarantees assume exchangeability and do not hold under distribution shift.</p>
        </Card>
        <Card title="External validation">
          {ext.data ? (<p className="text-sm" data-testid="ext-present">Evaluated on independent data ({ext.data.source}; n={ext.data.n}): sensitivity {pct(ext.data.metrics_at_saved_threshold.sensitivity)}, specificity {pct(ext.data.metrics_at_saved_threshold.specificity)}, ROC-AUC {ext.data.metrics_at_saved_threshold.roc_auc.toFixed(3)}. {ext.data.note}</p>)
            : <p className="text-sm text-amber-900" data-testid="ext-absent">No external validation has been performed. All figures above come from one dataset and do not demonstrate performance on other populations.</p>}
        </Card>
        <Card title="Calibration methods (out-of-fold, training data)">
          <ul className="text-sm">{ev.calibration.comparison.map((m) => <li key={m.method}>{m.method}{m.method === ev.calibration.selected ? " ✓" : ""}: Brier {m.brier.toFixed(4)}, ECE {m.ece.toFixed(4)}</li>)}</ul>
          <p className="mt-1 text-xs text-slate-600">{ev.calibration.note}</p>
        </Card>
        <Card title="Evaluation limitations"><ul className="list-disc space-y-1 pl-5 text-sm">{ev.limitations.map((l) => <li key={l}>{l}</li>)}</ul></Card>
      </>)}
    </div>
  );
}
