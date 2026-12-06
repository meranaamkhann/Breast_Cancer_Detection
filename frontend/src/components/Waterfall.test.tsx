import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { predictResponse } from "../test-fixtures";
import Waterfall, { buildWaterfall } from "./Waterfall";

describe("waterfall", () => {
  const e = predictResponse.explanation!;
  it("is additive: baseline + contributions + other = final output", () => {
    const rows = buildWaterfall(e.base_value!, e.contributions!, e.other_features_sum, e.n_other_features);
    const final = rows[rows.length - 1].end;
    expect(final).toBeCloseTo(0.37 + 0.3 - 0.05 + 0.28, 10);
    expect(rows[0].kind).toBe("base");
  });
  it("renders an accessible chart", () => {
    render(<Waterfall base={e.base_value!} contributions={e.contributions!} otherSum={e.other_features_sum} nOther={e.n_other_features} />);
    expect(screen.getByRole("img", { name: /waterfall/i })).toBeInTheDocument();
    expect(screen.getByText(/28 other features/)).toBeInTheDocument();
  });
});
