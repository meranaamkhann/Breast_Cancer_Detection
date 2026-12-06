import { useEffect, useMemo, useRef, useState } from "react";
import Radar from "../components/Radar";
import ResultPanel from "../components/ResultPanel";
import { Card, Status, useLoad } from "../components/ui";
import Waterfall from "../components/Waterfall";
import { BASE, FEATURES, GROUP_LABEL, HELP, SAMPLE, STATS, toPayload, validate, type FormValues } from "../lib/features";
import { AXIS_LABEL, defaultsFromRanges, fmt, normalize, stepFor } from "../lib/ranges";
import { api } from "../services/api";
import type { PredictResponse } from "../types";

const DEBOUNCE_MS = 350;
const TAB_LABEL: Record<(typeof STATS)[number], string> = { mean: "Mean", se: "Std. error", worst: "Worst" };
const SERIES = [
  { stat: "mean", name: "Mean", color: "#0f7f7a" },
  { stat: "se", name: "Standard error", color: "#1d3a63" },
  { stat: "worst", name: "Worst", color: "#e11d48" },
] as const;

export default function Workspace() {
  const info = useLoad(api.info);
  const ranges = info.data?.feature_ranges;
  const [raw, setRaw] = useState<FormValues>({});
  const [tab, setTab] = useState<(typeof STATS)[number]>("mean");
  const [live, setLive] = useState(true);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [explained, setExplained] = useState<PredictResponse | null>(null);
  const [pending, setPending] = useState(false);
  const [busyExplain, setBusyExplain] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const seq = useRef(0);

  useEffect(() => { if (ranges && Object.keys(raw).length === 0) setRaw(defaultsFromRanges(ranges)); }, [ranges, raw]);

  const errors = useMemo(() => (Object.keys(raw).length ? validate(raw) : { _: "empty" }), [raw]);
  const valid = Object.keys(errors).length === 0;
  const numeric = useMemo(() => (valid ? toPayload(raw) : null), [raw, valid]);

  async function run(explain: boolean) {
    if (!numeric) return;
    const id = ++seq.current;
    setPending(true); setError(null);
    try {
      const r = await api.predict(numeric, explain);
      if (id !== seq.current) return;  // a newer request superseded this one
      setResult(r); if (explain) setExplained(r);
    } catch (e) { if (id === seq.current) setError((e as Error).message); }
    finally { if (id === seq.current) { setPending(false); setBusyExplain(false); } }
  }

  // Live mode: debounce, skip SHAP for speed (explanations are on demand), ignore stale responses.
  useEffect(() => {
    setExplained(null);
    if (!live || !valid) return;
    const t = setTimeout(() => { void run(false); }, DEBOUNCE_MS);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [raw, live]);

  if (info.error) return <Status error={info.error} loading={false} />;
  if (!ranges) return <Status error={null} loading />;

  const set = (f: string, v: string) => setRaw((p) => ({ ...p, [f]: v }));
  const radar = SERIES.map((s) => ({ name: s.name, color: s.color, values: numeric ? normalize(numeric, ranges, s.stat) : Array(10).fill(0) }));

  return (
    <div className="grid gap-5 lg:grid-cols-[320px_minmax(0,1fr)_340px]">
      <section aria-label="Measurements" className="rounded-xl bg-navy-900 p-4 text-slate-100 lg:sticky lg:top-4 lg:max-h-[calc(100vh-2rem)] lg:self-start lg:overflow-y-auto">
        <h2 className="text-lg font-semibold">Nuclear measurements</h2>
        <div role="tablist" className="mt-3 grid grid-cols-3 gap-1 text-xs">
          {STATS.map((s) => (
            <button key={s} role="tab" aria-selected={tab === s} onClick={() => setTab(s)}
              className={`rounded px-2 py-1.5 ${tab === s ? "bg-teal-600 text-white" : "bg-navy-700 text-slate-200 hover:bg-navy-700/70"}`}>{TAB_LABEL[s]}</button>))}
        </div>
        <p className="mt-2 text-[11px] text-slate-400">{GROUP_LABEL[tab]} · slider range 0 → training-set maximum; type an exact value if needed.</p>
        <div className="mt-3 space-y-4">
          {BASE.map((b) => {
            const f = `${b}_${tab}`, rg = ranges[f], txt = raw[f] ?? "", n = Number(txt), bad = errors[f];
            const max = Math.max(rg.max, Number.isFinite(n) ? n : 0);
            return (
              <div key={f}>
                <div className="flex items-center justify-between gap-2">
                  <label htmlFor={`s-${f}`} className="text-sm" title={HELP[b]}>{AXIS_LABEL(b)}</label>
                  <input aria-label={`${f} value`} aria-invalid={!!bad} inputMode="decimal" value={txt} onChange={(e) => set(f, e.target.value)}
                    className={`w-24 rounded bg-navy-800 px-2 py-0.5 text-right text-sm tabular-nums text-teal-200 ${bad ? "ring-2 ring-red-400" : ""}`} />
                </div>
                <input id={`s-${f}`} aria-label={f} type="range" min={0} max={max} step={stepFor(rg.max)}
                  value={Number.isFinite(n) && n >= 0 ? n : rg.mean} onChange={(e) => set(f, fmt(Number(e.target.value)))}
                  className="mt-1 w-full accent-teal-500" />
                <div className="flex justify-between text-[10px] text-slate-400"><span>0</span><span>{fmt(rg.max)}</span></div>
                {bad && <p role="alert" className="text-xs text-red-300">{bad}</p>}
              </div>);
          })}
        </div>
        <div className="mt-5 flex flex-col gap-2 text-sm">
          <button className="rounded border border-teal-400 px-3 py-1.5 text-teal-200"
            onClick={() => setRaw(Object.fromEntries(FEATURES.map((f) => [f, String(SAMPLE[f])])))}>
            Load sample (educational demonstration: first record of the public WDBC dataset)
          </button>
          <button className="rounded border border-slate-500 px-3 py-1.5" onClick={() => setRaw(defaultsFromRanges(ranges))}>Reset to training means</button>
          <label className="flex items-center gap-2 text-xs text-slate-300">
            <input type="checkbox" checked={live} onChange={(e) => setLive(e.target.checked)} className="accent-teal-500" /> Live update
          </label>
          {!live && <button disabled={!valid || pending} onClick={() => void run(false)} className="rounded bg-teal-600 px-3 py-1.5 text-white disabled:opacity-50">Run analysis</button>}
        </div>
      </section>

      <div className="min-w-0 space-y-5">
        <header>
          <h1 className="text-3xl font-bold text-navy-900">Tumour measurement workspace</h1>
          <p className="mt-2 max-w-3xl text-sm text-slate-700">
            Explore how fine-needle-aspirate nuclear measurements relate to a model’s malignant/benign output. Move the sliders (or type exact values); the
            panel on the right updates with a calibrated model estimate, a conformal prediction set and input-quality warnings. This is a research and
            teaching tool — it does not diagnose, and its outputs must not guide care.
          </p>
        </header>
        {!valid && <p role="alert" className="rounded bg-red-50 p-3 text-sm text-red-800">{Object.keys(errors).filter((k) => k !== "_").length} field(s) invalid — predictions are paused until every value is a finite number ≥ 0. Nothing is auto-filled.</p>}
        <Card title="Measurement profile"><Radar series={radar} /></Card>
        <Card title="Why this output?">
          {explained?.explanation?.contributions ? (<>
            <Waterfall base={explained.explanation.base_value ?? 0} contributions={explained.explanation.contributions}
              otherSum={explained.explanation.other_features_sum} nOther={explained.explanation.n_other_features} />
            <p className="mt-2 text-xs text-slate-600">Units: {explained.explanation.units}. {explained.explanation.caveat}</p>
          </>) : explained?.explanation?.unavailable ? (
            <p className="text-sm text-slate-600">Explanation unavailable: {explained.explanation.unavailable}</p>
          ) : (<>
            <p className="text-sm text-slate-600">SHAP explanations are computed on demand (they are slower than a prediction).</p>
            <button disabled={!valid || busyExplain} onClick={() => { setBusyExplain(true); void run(true); }}
              className="mt-2 rounded bg-navy-900 px-4 py-1.5 text-sm text-white disabled:opacity-50">{busyExplain ? "Computing…" : "Explain this prediction"}</button>
          </>)}
        </Card>
      </div>

      <div className="lg:sticky lg:top-4 lg:self-start"><ResultPanel r={result} loading={pending} error={error} /></div>
    </div>
  );
}
