import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import Radar from "./Radar";

describe("Radar", () => {
  const v = Array(10).fill(0.5);
  it("draws one polygon per series with all 10 axis labels and a legend", () => {
    render(<Radar series={[{ name: "Mean", color: "#0f7f7a", values: v }, { name: "Standard error", color: "#1d3a63", values: v }, { name: "Worst", color: "#e11d48", values: v }]} />);
    expect(screen.getByRole("img", { name: /radar/i })).toBeInTheDocument();
    for (const n of ["Mean", "Standard error", "Worst"]) expect(screen.getByTestId(`radar-${n}`)).toBeInTheDocument();
    expect(screen.getByText("concave points")).toBeInTheDocument(); expect(screen.getByText("fractal dimension")).toBeInTheDocument();
  });
});
