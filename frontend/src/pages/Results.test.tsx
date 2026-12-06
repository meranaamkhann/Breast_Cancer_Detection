import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { predictResponse } from "../test-fixtures";
import Results from "./Results";

describe("Results page", () => {
  it("asks for an analysis when there is no result", () => {
    render(<Results r={null} />);
    expect(screen.getByText(/Run an analysis/)).toBeInTheDocument();
  });
  it("presents a model output, not a diagnosis, with uncertainty, conformal set and explanation", () => {
    render(<Results r={predictResponse} />);
    expect(screen.getByText(/Model classification: malignant/)).toBeInTheDocument();
    expect(screen.getByText(/not a diagnosis/i)).toBeInTheDocument();
    expect(screen.getByRole("note")).toHaveTextContent(/educational and research prototype/);
    expect(screen.getByRole("alert")).toHaveTextContent(/outside the training range/);
    expect(screen.getByTestId("conformal")).toHaveTextContent("malignant");
    expect(screen.getByRole("img", { name: /waterfall/i })).toBeInTheDocument();
    expect(screen.getByText("90.0%")).toBeInTheDocument();
  });
  it("degrades gracefully when explanations are unavailable", () => {
    render(<Results r={{ ...predictResponse, explanation: { unavailable: "shap is not installed" } }} />);
    expect(screen.getByText(/Explanation unavailable: shap is not installed/)).toBeInTheDocument();
  });
  it("notes when no heuristic flags are raised without claiming reliability", () => {
    render(<Results r={{ ...predictResponse, uncertainty: { level: "no_flags", reasons: [], basis: "b" } }} />);
    expect(screen.getByText(/does not guarantee reliability/)).toBeInTheDocument();
  });
});
