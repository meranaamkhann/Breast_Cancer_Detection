import { api } from "../services/api";
import { Card, Disclaimer, Status, pct, useLoad } from "../components/ui";

export default function Overview() {
  const info = useLoad(api.info), ev = useLoad(api.metrics), hist = useLoad(api.history);
  const t = ev.data?.test.at_threshold;
  return (
    <div className="space-y-4">
      <Disclaimer />
      <Status error={info.error ?? ev.error} loading={!info.data || !ev.data} />
      {info.data && ev.data && t && (<>
        <div className="grid gap-4 md:grid-cols-2">
          <Card title="Model">
            <dl className="space-y-1 text-sm">
              <div><dt className="inline font-medium">Algorithm: </dt><dd className="inline">{info.data.model_name}</dd></div>
              <div><dt className="inline font-medium">Calibration: </dt><dd className="inline">{info.data.calibration_method}</dd></div>
              <div><dt className="inline font-medium">Version: </dt><dd className="inline">{info.data.model_version}</dd></div>
              <div><dt className="inline font-medium">Decision threshold: </dt><dd className="inline">{info.data.decision_threshold.toFixed(3)}</dd></div>
            </dl>
          </Card>
          <Card title="Dataset">
            <p className="text-sm">{info.data.training_dataset.name}: {info.data.training_dataset.n_train} training rows (stratified 80/20 split).</p>
            <p className="mt-1 text-xs text-slate-600">Source recorded: {info.data.training_dataset.provenance.source ?? "unknown"}</p>
          </Card>
        </div>
        <Card title={`Held-out test performance (n=${ev.data.test.n}, ${ev.data.test.n_malignant} malignant)`}>
          <div className="grid grid-cols-2 gap-3 md:grid-cols-4 text-sm">
            {["sensitivity", "specificity", "roc_auc", "brier"].map((k) => (
              <div key={k} className="rounded bg-slate-50 p-3">
                <div className="text-xs uppercase text-slate-500">{k.replace("_", "-")}</div>
                <div className="text-xl font-semibold text-navy-900">{k === "brier" ? t[k].toFixed(3) : k === "roc_auc" ? t[k].toFixed(3) : pct(t[k])}</div>
                {ev.data!.test.ci_95[k] && <div className="text-xs text-slate-500">95% CI {ev.data!.test.ci_95[k].map((v) => (k === "brier" || k === "roc_auc" ? v.toFixed(3) : pct(v))).join(" – ")}</div>}
              </div>))}
          </div>
          <p className="mt-3 text-xs text-slate-600">Intervals are stratified-bootstrap CIs on a single held-out set. They do not represent performance on new populations.</p>
        </Card>
        <Card title="Limitations"><ul className="list-disc space-y-1 pl-5 text-sm">{info.data.limitations.map((l) => <li key={l}>{l}</li>)}</ul></Card>
      </>)}
      <Card title="Recent predictions">
        {hist.error ? <p role="alert" className="text-sm text-red-800">Could not load prediction history: {hist.error}</p>
          : !hist.data ? <p className="text-sm text-slate-500">Loading…</p>
          : hist.data.enabled ? (hist.data.items.length ? <ul className="text-sm">{hist.data.items.map((i) => <li key={i.id}>{new Date(i.created_at).toLocaleString()} – {i.predicted_class} ({pct(i.probability_malignant)})</li>)}</ul> : <p className="text-sm">No stored predictions.</p>)
          : <p className="text-sm text-slate-600">Prediction history is disabled (default). Enable with STORE_PREDICTIONS=true.</p>}
      </Card>
    </div>
  );
}
