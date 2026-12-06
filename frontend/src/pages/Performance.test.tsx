import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { evaluation } from "../test-fixtures";

vi.mock("../services/api", () => ({
  api: { metrics: vi.fn(), externalValidation: vi.fn(), info: vi.fn(), history: vi.fn() }, API_BASE: "",
}));
import { api } from "../services/api";
import Overview from "./Overview";
import Performance from "./Performance";

describe("Performance page", () => {
  it("renders charts from API data and states that no external validation exists", async () => {
    (api.metrics as ReturnType<typeof vi.fn>).mockResolvedValue(evaluation);
    (api.externalValidation as ReturnType<typeof vi.fn>).mockRejectedValue(new Error("404"));
    render(<Performance />);
    expect(await screen.findByRole("img", { name: /ROC|Sensitivity versus/i })).toBeInTheDocument();
    expect(await screen.findByTestId("ext-absent")).toHaveTextContent(/No external validation/);
    expect(screen.getAllByText(/false negatives/i).length).toBeGreaterThan(0);
    expect(screen.getByRole("img", { name: /Sensitivity and specificity versus threshold/ })).toBeInTheDocument();
  });
  it("shows an error state when the API is down", async () => {
    (api.metrics as ReturnType<typeof vi.fn>).mockRejectedValue(new Error("Cannot reach the API server"));
    (api.externalValidation as ReturnType<typeof vi.fn>).mockRejectedValue(new Error("x"));
    render(<Performance />);
    expect(await screen.findByRole("alert")).toHaveTextContent(/Cannot reach the API server/);
  });
  it("overview shows an error state, never invented metrics", async () => {
    (api.info as ReturnType<typeof vi.fn>).mockRejectedValue(new Error("down"));
    (api.metrics as ReturnType<typeof vi.fn>).mockRejectedValue(new Error("down"));
    (api.history as ReturnType<typeof vi.fn>).mockResolvedValue({ enabled: false, items: [] });
    render(<Overview />);
    expect(await screen.findByRole("alert")).toBeInTheDocument();
    expect(screen.queryByText(/sensitivity/i)).not.toBeInTheDocument();
  });
  it("overview does not claim history is disabled when the history request failed", async () => {
    (api.info as ReturnType<typeof vi.fn>).mockRejectedValue(new Error("down"));
    (api.metrics as ReturnType<typeof vi.fn>).mockRejectedValue(new Error("down"));
    (api.history as ReturnType<typeof vi.fn>).mockRejectedValue(new Error("history down"));
    render(<Overview />);
    expect(await screen.findByText(/Could not load prediction history: history down/)).toBeInTheDocument();
    expect(screen.queryByText(/history is disabled/i)).not.toBeInTheDocument();
  });
});
