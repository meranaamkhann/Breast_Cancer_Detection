import { afterEach, describe, expect, it, vi } from "vitest";
import { api, ApiError } from "./api";

const mockFetch = (status: number, body: unknown) =>
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ ok: status < 400, status, json: async () => body }));
afterEach(() => vi.unstubAllGlobals());

describe("api client", () => {
  it("posts JSON and returns the body", async () => {
    mockFetch(200, { predicted_class: "benign" });
    const r = await api.predict({ radius_mean: 1 });
    expect(r.predicted_class).toBe("benign");
    const [url, init] = (fetch as unknown as ReturnType<typeof vi.fn>).mock.calls[0];
    expect(url).toBe("/api/v1/predict?explain=true"); expect(init.method).toBe("POST"); expect(JSON.parse(init.body)).toEqual({ radius_mean: 1 });
  });
  it("can skip explanations for live updates", async () => {
    mockFetch(200, { predicted_class: "benign" });
    await api.predict({}, false);
    expect((fetch as unknown as ReturnType<typeof vi.fn>).mock.calls[0][0]).toBe("/api/v1/predict?explain=false");
  });
  it("maps 422 validation details to a readable error", async () => {
    mockFetch(422, { error: "invalid_input", details: [{ field: "radius_mean", message: "must be >= 0" }] });
    await expect(api.predict({})).rejects.toThrow("radius_mean: must be >= 0");
  });
  it("turns an empty 5xx (dead backend behind a proxy) into an actionable message", async () => {
    mockFetch(500, {});
    await expect(api.info()).rejects.toThrow(/Is the backend running on port 8000.*make pipeline/);
  });
  it("surfaces the server's own 503 detail (e.g. missing artifacts)", async () => {
    mockFetch(503, { detail: "Missing artifact artifacts/model.joblib. Run `make pipeline` first." });
    await expect(api.metrics()).rejects.toThrow(/Missing artifact/);
  });
  it("reports rate limiting clearly", async () => {
    mockFetch(429, { error: "rate_limited" });
    await expect(api.predict({})).rejects.toThrow(/Too many requests/);
  });
  it("reports an unreachable server", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("down")));
    const e = await api.info().catch((x) => x);
    expect(e).toBeInstanceOf(ApiError); expect(e.status).toBe(0); expect(e.message).toMatch(/Cannot reach/);
  });
});
