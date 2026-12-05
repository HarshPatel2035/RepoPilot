/// <reference types="vitest/config" />
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// In development the API runs separately on :8000; in production FastAPI serves this build.
const API = "http://localhost:8000";
const API_PATHS = ["/repos", "/traces", "/stats", "/classify-issue", "/health", "/auth"];

export default defineConfig({
  plugins: [react()],
  server: { proxy: Object.fromEntries(API_PATHS.map((path) => [path, API])) },
  test: { environment: "jsdom" },
});
