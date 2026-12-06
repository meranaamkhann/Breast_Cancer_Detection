import { useState } from "react";
import { Card, Disclaimer } from "../components/ui";
import { BASE, FEATURES, GROUP_LABEL, HELP, SAMPLE, STATS, toPayload, validate, type FormValues } from "../lib/features";
import { api } from "../services/api";
import type { PredictResponse } from "../types";

export default function Predict({ onResult }: { onResult: (r: PredictResponse) => void }) {
  const [values, setValues] = useState<FormValues>({});
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [serverError, setServerError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(e: React.FormEvent) {
    e.preventDefault(); setServerError(null);
    const errs = validate(values); setErrors(errs);
    if (Object.keys(errs).length) return;
    setBusy(true);
    try { onResult(await api.predict(toPayload(values))); }
    catch (err) { setServerError((err as Error).message); }
    finally { setBusy(false); }
  }
  return (
    <form onSubmit={submit} noValidate className="space-y-4">
      <Disclaimer />
      <Card>
        <div className="flex flex-wrap items-center gap-3">
          <p className="text-sm text-slate-700">Enter the 30 numeric measurements from a digitised fine-needle-aspirate image. All fields are required.</p>
          <button type="button" className="rounded border border-teal-600 px-3 py-1 text-sm text-teal-600"
            onClick={() => { setValues(Object.fromEntries(FEATURES.map((f) => [f, String(SAMPLE[f])]))); setErrors({}); }}>
            Load sample (educational demonstration: first record of the public WDBC dataset)
          </button>
        </div>
      </Card>
      {STATS.map((s) => (
        <Card key={s} title={GROUP_LABEL[s]}>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
            {BASE.map((b) => { const f = `${b}_${s}`; return (
              <label key={f} className="block text-xs">
                <span className="font-medium text-slate-800">{b.replace("_", " ")}</span>
                <input inputMode="decimal" aria-label={f} aria-invalid={!!errors[f]} value={values[f] ?? ""}
                  onChange={(e) => setValues({ ...values, [f]: e.target.value })}
                  className={`mt-1 w-full rounded border px-2 py-1 text-sm ${errors[f] ? "border-red-500" : "border-slate-300"}`} />
                <span className="text-slate-500">{HELP[b]}</span>
                {errors[f] && <span role="alert" className="block text-red-700">{errors[f]}</span>}
              </label>); })}
          </div>
        </Card>))}
      {serverError && <p role="alert" className="rounded bg-red-50 p-3 text-sm text-red-800">{serverError}</p>}
      <button disabled={busy} className="rounded bg-navy-900 px-5 py-2 text-white disabled:opacity-50">{busy ? "Analysing…" : "Run analysis"}</button>
    </form>
  );
}
