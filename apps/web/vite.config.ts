import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The FastAPI DSP engine runs on :8008 in dev. We proxy `/api` to it so the
// frontend can use relative URLs and avoid CORS entirely. Override the target
// with VITE_API_TARGET if you run the API on a different host/port.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5178,
    proxy: {
      "/api": {
        target: process.env.VITE_API_TARGET ?? "http://localhost:8008",
        changeOrigin: true,
      },
    },
  },
});
