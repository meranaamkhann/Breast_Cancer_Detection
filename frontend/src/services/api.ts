import type { Evaluation, ExternalValidation, GlobalShap, ModelInfo, PredictResponse } from "../types";

export const API_BASE: string = (import.meta.env?.VITE_API_BASE as string | undefined) ?? "";

export class ApiError extends Error {
  constructor(public status: number, public details: { field?: string; message: string }[]) {
    super(details.map((d) => (d.field ? `${d.field}: ` : "") + d.message).join("; ") || `HTTP ${status}`);
  }
}
async function req<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try { res = await fetch(API_BASE + path, init); } catch { throw new ApiError(0, [{ message: "Cannot reach the API server" }]); }
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const msg = res.status === 429 ? "Too many requests - please wait and retry"
      : typeof body.detail === "string" ? body.detail
      : body.error ? String(body.error)
      : res.status >= 500 ? `The API did not return a usable response (HTTP ${res.status}). Is the backend running on port 8000, and have the model artifacts been generated (make pipeline)?`
      : `Request failed (HTTP ${res.status})`;
    throw new ApiError(res.status, body.details ?? [{ message: msg }]);
  }
  return body as T;
}
export const api = {
  predict: (payload: Record<string, number>, explain = true) =>
    req<PredictResponse>(`/api/v1/predict?explain=${explain}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) }),
  info: () => req<ModelInfo>("/api/v1/model/info"),
  metrics: () => req<Evaluation>("/api/v1/model/metrics"),
  globalShap: () => req<GlobalShap>("/api/v1/model/explainability"),
  externalValidation: () => req<ExternalValidation>("/api/v1/model/external-validation"),
  history: () => req<{ enabled: boolean; items: { id: string; created_at: string; predicted_class: string; probability_malignant: number }[] }>("/api/v1/predictions"),
};
