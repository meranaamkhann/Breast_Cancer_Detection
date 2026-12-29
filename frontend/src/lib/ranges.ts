import type { FeatureRange } from "../types";
import { BASE, FEATURES, STATS } from "./features";

/** Slider step ~ range/200, snapped to a power of ten so values stay readable. */
export function stepFor(max: number): number {
  if (!(max > 0)) return 0.01;
  return Number(`1e${Math.floor(Math.log10(max / 200))}`); // exact decimal (Math.pow gives 0.00009999…)
}
export const fmt = (n: number) => String(Number(n.toPrecision(4)));

/** Starting point = mean of the TRAINING data (as reported by the API), formatted as editable text. */
export function defaultsFromRanges(r: Record<string, FeatureRange>): Record<string, string> {
  return Object.fromEntries(FEATURES.map((f) => [f, fmt(r[f].mean)]));
}

/** value / training max, clipped to [0, 1] - for the radar chart only (display normalisation, not model input). */
export function normalize(values: Record<string, number>, r: Record<string, FeatureRange>, stat: (typeof STATS)[number]): number[] {
  return BASE.map((b) => {
    const f = `${b}_${stat}`;
    const v = values[f], max = r[f].max;
    return !Number.isFinite(v) || !(max > 0) ? 0 : Math.min(1, Math.max(0, v / max));
  });
}
export const AXIS_LABEL = (b: string) => b.replace("_", " ");
