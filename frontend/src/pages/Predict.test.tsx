import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { predictResponse } from "../test-fixtures";
import Predict from "./Predict";

vi.mock("../services/api", () => ({ api: { predict: vi.fn() }, API_BASE: "" }));
import { api } from "../services/api";
const predict = api.predict as unknown as ReturnType<typeof vi.fn>;

describe("Prediction form", () => {
  beforeEach(() => { predict.mockReset(); }); // braces: a returned function would run as teardown

  it("blocks submission and flags all 30 empty fields (no silent defaults)", async () => {
    const user = userEvent.setup(); const onResult = vi.fn();
    render(<Predict onResult={onResult} />);
    await user.click(screen.getByRole("button", { name: /run analysis/i }));
    expect(screen.getAllByRole("alert")).toHaveLength(30);
    expect(predict).not.toHaveBeenCalled(); expect(onResult).not.toHaveBeenCalled();
  });

  it("flags negative and non-numeric values", async () => {
    const user = userEvent.setup();
    render(<Predict onResult={vi.fn()} />);
    await user.click(screen.getByRole("button", { name: /load sample/i }));
    await user.clear(screen.getByLabelText("radius_mean")); await user.type(screen.getByLabelText("radius_mean"), "-2");
    await user.clear(screen.getByLabelText("area_mean")); await user.type(screen.getByLabelText("area_mean"), "abc");
    await user.click(screen.getByRole("button", { name: /run analysis/i }));
    expect(screen.getAllByRole("alert")).toHaveLength(2);
    expect(predict).not.toHaveBeenCalled();
  });

  it("sample is clearly labelled and submits a numeric payload to the API", async () => {
    predict.mockResolvedValue(predictResponse);
    const user = userEvent.setup(); const onResult = vi.fn();
    render(<Predict onResult={onResult} />);
    expect(screen.getByRole("button", { name: /educational demonstration/i })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /load sample/i }));
    await user.click(screen.getByRole("button", { name: /run analysis/i }));
    expect(predict).toHaveBeenCalledTimes(1);
    const payload = predict.mock.calls[0][0];
    expect(Object.keys(payload)).toHaveLength(30); expect(payload.radius_mean).toBe(17.99);
    expect(onResult).toHaveBeenCalledWith(predictResponse);
  });

  it("shows server-side errors", async () => {
    predict.mockRejectedValue(new Error("radius_mean: must be >= 0"));
    const user = userEvent.setup();
    render(<Predict onResult={vi.fn()} />);
    await user.click(screen.getByRole("button", { name: /load sample/i }));
    await user.click(screen.getByRole("button", { name: /run analysis/i }));
    expect(await screen.findByRole("alert")).toHaveTextContent("must be >= 0");
  });

  it("always shows the research-only disclaimer", () => {
    render(<Predict onResult={vi.fn()} />);
    expect(screen.getByRole("note")).toHaveTextContent(/has not been validated for clinical use/);
  });
});
