export const BASE = ["radius","texture","perimeter","area","smoothness","compactness","concavity","concave_points","symmetry","fractal_dimension"] as const;
export const STATS = ["mean","se","worst"] as const;
export const FEATURES: string[] = STATS.flatMap((s) => BASE.map((b) => `${b}_${s}`));

export const GROUP_LABEL: Record<string, string> = {
  mean: "Mean values", se: "Standard error", worst: "Worst (largest) values",
};
export const HELP: Record<string, string> = {
  radius: "Mean distance from centre to perimeter", texture: "Std. dev. of grey-scale values",
  perimeter: "Nucleus boundary length", area: "Nucleus area", smoothness: "Local variation in radius lengths",
  compactness: "perimeter² / area − 1", concavity: "Severity of concave contour portions",
  concave_points: "Number of concave contour portions", symmetry: "Nucleus symmetry", fractal_dimension: "Coastline approximation − 1",
};

/** First record of the public WDBC dataset - an educational demonstration only. */
export const SAMPLE: Record<string, number> = Object.fromEntries(FEATURES.map((f, i) => [f, [
  17.99,10.38,122.8,1001,0.1184,0.2776,0.3001,0.1471,0.2419,0.07871,
  1.095,0.9053,8.589,153.4,0.006399,0.04904,0.05373,0.01587,0.03003,0.006193,
  25.38,17.33,184.6,2019,0.1622,0.6656,0.7119,0.2654,0.4601,0.1189][i]]));

export type FormValues = Record<string, string>;

/** Returns field -> error message. Never substitutes defaults for missing/invalid input. */
export function validate(values: FormValues): Record<string, string> {
  const errors: Record<string, string> = {};
  for (const f of FEATURES) {
    const raw = (values[f] ?? "").trim();
    if (raw === "") { errors[f] = "Required"; continue; }
    const n = Number(raw);
    if (!Number.isFinite(n)) errors[f] = "Must be a finite number";
    else if (n < 0) errors[f] = "Must be ≥ 0";
  }
  return errors;
}
export const toPayload = (v: FormValues) => Object.fromEntries(FEATURES.map((f) => [f, Number(v[f])]));
