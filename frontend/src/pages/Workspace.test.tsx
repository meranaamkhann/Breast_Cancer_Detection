import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { FEATURES } from "../lib/features";
import { predictResponse } from "../test-fixtures";
import type { ModelInfo } from "../types";

vi.mock("../services/api", () => ({ api: { info: vi.fn(), predict: vi.fn() }, API_BASE: "" }));
import { api } from "../services/api";
import Workspace from "./Workspace";

const info = vi.mocked(api.info), predict = vi.mocked(api.predict);
// SYNTHETIC ranges for UI tests only.
const ranges = Object.fromEntries(FEATURES.map((f) => [f, { min: 1, max: 100, mean: 10 }]));
const lastPayload = () => predict.mock.calls[predict.mock.calls.length - 1][0];

beforeEach(() => {
  info.mockReset(); predict.mockReset();
  info.mockResolvedValue({ feature_ranges: ranges } as unknown as ModelInfo);
  predict.mockResolvedValue(predictResponse);
});

describe("Workspace", () => {
  it("builds sliders from API-provided training ranges and starts at the training means", async () => {
    render(<Workspace />);
    expect(await screen.findAllByRole("slider")).toHaveLength(10);
    expect(screen.getByLabelText("radius_mean")).toHaveValue("10");
    await userEvent.setup().click(screen.getByRole("tab", { name: "Worst" }));
    expect(screen.getByLabelText("radius_worst")).toBeInTheDocument();
  });

  it("runs a live prediction (without SHAP) from the initial values and renders the result panel and radar", async () => {
    render(<Workspace />);
    expect(await screen.findByTestId("class")).toHaveTextContent("malignant");
    expect(predict).toHaveBeenCalledWith(expect.objectContaining({ radius_mean: 10 }), false);
    expect(Object.keys(predict.mock.calls[0][0])).toHaveLength(30);
    for (const n of ["Mean", "Standard error", "Worst"]) expect(screen.getByTestId(`radar-${n}`)).toBeInTheDocument();
    expect(screen.getAllByRole("note").length).toBeGreaterThan(0);
  });

  it("re-predicts after a slider moves, debounced, using the new value", async () => {
    render(<Workspace />);
    await screen.findByTestId("class");
    predict.mockClear();
    const slider = screen.getByLabelText("radius_mean", { selector: "input[type=range]" });
    fireEvent.change(slider, { target: { value: "50" } }); fireEvent.change(slider, { target: { value: "60" } });
    await waitFor(() => expect(predict).toHaveBeenCalledTimes(1));  // two rapid moves -> one call
    expect(lastPayload().radius_mean).toBe(60);
  });

  it("pauses predictions and flags invalid typed values - nothing is auto-filled", async () => {
    render(<Workspace />);
    await screen.findByTestId("class");
    predict.mockClear();
    const box = screen.getByLabelText("radius_mean value");
    await userEvent.setup().clear(box); await userEvent.setup().type(box, "abc");
    expect((await screen.findAllByRole("alert")).length).toBeGreaterThan(0);
    await new Promise((r) => setTimeout(r, 600));
    expect(predict).not.toHaveBeenCalled();
    expect(box).toHaveValue("abc");
  });

  it("loads the labelled educational sample", async () => {
    render(<Workspace />);
    await screen.findByTestId("class");
    await userEvent.setup().click(screen.getByRole("button", { name: /educational demonstration/i }));
    await waitFor(() => expect(lastPayload().radius_mean).toBe(17.99));
  });

  it("computes SHAP only on demand and shows the waterfall", async () => {
    render(<Workspace />);
    await screen.findByTestId("class");
    expect(screen.queryByRole("img", { name: /waterfall/i })).not.toBeInTheDocument();
    await userEvent.setup().click(screen.getByRole("button", { name: /explain this prediction/i }));
    expect(await screen.findByRole("img", { name: /waterfall/i })).toBeInTheDocument();
    expect(predict).toHaveBeenLastCalledWith(expect.any(Object), true);
  });

  it("shows API errors in the result panel", async () => {
    predict.mockRejectedValue(new Error("Cannot reach the API server"));
    render(<Workspace />);
    const panel = await screen.findByText(/Cannot reach the API server/);
    expect(within(panel.closest("aside") as HTMLElement).getByRole("alert")).toBeInTheDocument();
  });

  it("shows an error state if model info cannot be loaded", async () => {
    info.mockRejectedValue(new Error("down"));
    render(<Workspace />);
    expect(await screen.findByRole("alert")).toHaveTextContent(/down/);
    expect(screen.queryAllByRole("slider")).toHaveLength(0);
  });

  it("can switch to manual mode and run on click", async () => {
    render(<Workspace />);
    await screen.findByTestId("class");
    const user = userEvent.setup();
    await user.click(screen.getByRole("checkbox", { name: /live update/i }));
    predict.mockClear();
    await user.click(screen.getByRole("button", { name: /run analysis/i }));
    await waitFor(() => expect(predict).toHaveBeenCalledTimes(1));
  });
});
