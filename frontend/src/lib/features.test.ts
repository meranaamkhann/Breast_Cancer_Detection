import { describe, expect, it } from "vitest";
import { FEATURES, SAMPLE, toPayload, validate } from "./features";

describe("feature form validation", () => {
  const full = () => Object.fromEntries(FEATURES.map((f) => [f, String(SAMPLE[f])]));
  it("has 30 features in UCI order", () => { expect(FEATURES).toHaveLength(30); expect(FEATURES[10]).toBe("radius_se"); });
  it("accepts the sample", () => expect(validate(full())).toEqual({}));
  it("flags missing, negative and non-numeric values", () => {
    const v = full(); v.radius_mean = ""; v.area_mean = "-3"; v.texture_mean = "abc"; v.perimeter_mean = "Infinity";
    expect(Object.keys(validate(v)).sort()).toEqual(["area_mean", "perimeter_mean", "radius_mean", "texture_mean"]);
  });
  it("builds a numeric payload", () => expect(typeof toPayload(full()).radius_mean).toBe("number"));
});
