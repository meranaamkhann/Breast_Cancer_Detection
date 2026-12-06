import { describe, expect, it } from "vitest";
import type { FeatureRange } from "../types";
import { FEATURES } from "./features";
import { defaultsFromRanges, normalize, stepFor } from "./ranges";

const ranges: Record<string, FeatureRange> = Object.fromEntries(FEATURES.map((f) => [f, { min: 1, max: 100, mean: 12.34567 }]));

describe("slider helpers", () => {
  it("chooses readable power-of-ten steps", () => {
    expect(stepFor(2501)).toBe(10); expect(stepFor(28.11)).toBe(0.1); expect(stepFor(0.1634)).toBe(0.0001); expect(stepFor(0)).toBe(0.01);
  });
  it("defaults come from training means, rounded to 4 significant digits", () => {
    const d = defaultsFromRanges(ranges); expect(Object.keys(d)).toHaveLength(30); expect(d.radius_mean).toBe("12.35");
  });
  it("normalises into [0,1] and clips", () => {
    const v = Object.fromEntries(FEATURES.map((f) => [f, 50])); v.radius_mean = 500; v.texture_mean = -3; v.area_mean = NaN;
    const n = normalize(v, ranges, "mean");
    expect(n[0]).toBe(1); expect(n[1]).toBe(0); expect(n[3]).toBe(0); expect(n[2]).toBeCloseTo(0.5); expect(n).toHaveLength(10);
  });
});
