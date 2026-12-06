import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { predictResponse } from "../test-fixtures";
import ResultPanel from "./ResultPanel";

describe("ResultPanel", () => {
  it("shows a prompt before any result and always the disclaimer", () => {
    render(<ResultPanel r={null} loading={false} error={null} />);
    expect(screen.getByText(/Adjust the measurements/)).toBeInTheDocument();
    expect(screen.getByRole("note")).toHaveTextContent(/Not validated for clinical use/);
  });
  it("shows a model output (not a diagnosis) with probabilities, conformal set and flags", () => {
    render(<ResultPanel r={predictResponse} loading={false} error={null} />);
    expect(screen.getByTestId("class")).toHaveTextContent("malignant");
    expect(screen.getByTestId("p-malignant")).toHaveTextContent("90.0%");
    expect(screen.getByTestId("conformal")).toHaveTextContent("malignant");
    expect(screen.getByTestId("flags")).toHaveTextContent(/outside the training range/);
    expect(screen.getByText(/does not rule out cancer/i)).toBeInTheDocument();
    expect(screen.queryByText(/diagnosis:/i)).not.toBeInTheDocument();
  });
  it("shows errors and loading states", () => {
    const { rerender } = render(<ResultPanel r={null} loading={true} error={null} />);
    expect(screen.getByText("Analysing…")).toBeInTheDocument();
    rerender(<ResultPanel r={null} loading={false} error="Cannot reach the API server" />);
    expect(screen.getByRole("alert")).toHaveTextContent("Cannot reach");
  });
});
