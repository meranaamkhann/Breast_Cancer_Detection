import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// When the backend is down the dev proxy would otherwise return an empty 500; answer with an actionable message instead.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
const apiProxy = (target: string) => ({
  target,
  configure: (proxy: any) => {
    proxy.on("error", (_err: unknown, _req: unknown, res: any) => {
      if (res && typeof res.writeHead === "function" && !res.headersSent) {
        res.writeHead(503, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ detail: `Cannot reach the API at ${target}. Start it from the repo root: uvicorn backend.app.main:app --port 8000` }));
      }
    });
  },
});

export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy: { "/api": apiProxy("http://localhost:8000"), "/static": apiProxy("http://localhost:8000") } },
  test: { environment: "jsdom", setupFiles: ["./src/test-setup.ts"], globals: false },
});
