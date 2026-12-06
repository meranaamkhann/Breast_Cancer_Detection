import { useState } from "react";
import Explainability from "./pages/Explainability";
import Overview from "./pages/Overview";
import Performance from "./pages/Performance";
import Predict from "./pages/Predict";
import Results from "./pages/Results";
import type { PredictResponse } from "./types";

const TABS = ["Overview", "Prediction", "Results", "Explainability", "Performance"] as const;
type Tab = (typeof TABS)[number];

export default function App() {
  const [tab, setTab] = useState<Tab>("Overview");
  const [result, setResult] = useState<PredictResponse | null>(null);
  return (
    <div className="min-h-screen text-slate-900">
      <header className="bg-navy-900 text-white">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-2 px-4 py-3">
          <h1 className="text-lg font-semibold">OncoPredict <span className="text-xs font-normal text-teal-500">research prototype · not for clinical use</span></h1>
          <nav aria-label="Primary" className="flex gap-1">
            {TABS.map((t) => (
              <button key={t} onClick={() => setTab(t)} aria-current={tab === t ? "page" : undefined}
                className={`rounded px-3 py-1 text-sm ${tab === t ? "bg-teal-600" : "hover:bg-navy-700"}`}>{t}</button>))}
          </nav>
        </div>
      </header>
      <main className="mx-auto max-w-6xl px-4 py-6">
        {tab === "Overview" && <Overview />}
        {tab === "Prediction" && <Predict onResult={(r) => { setResult(r); setTab("Results"); }} />}
        {tab === "Results" && <Results r={result} />}
        {tab === "Explainability" && <Explainability />}
        {tab === "Performance" && <Performance />}
      </main>
      <footer className="mx-auto max-w-6xl px-4 pb-8 text-xs text-slate-500">Educational and research prototype. Not a medical device.</footer>
    </div>
  );
}
