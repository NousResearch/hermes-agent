import path from "node:path";
import babel from "@rolldown/plugin-babel";
import tailwindcss from "@tailwindcss/vite";
import react, { reactCompilerPreset } from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const gatewayHost = process.env.HERMES_GATEWAY_HOST ?? "127.0.0.1";
const gatewayPort = process.env.HERMES_GATEWAY_PORT ?? "8787";
const httpTarget = `http://${gatewayHost}:${gatewayPort}`;
const wsTarget = `ws://${gatewayHost}:${gatewayPort}`;

export default defineConfig({
  plugins: [react(), babel({ presets: [reactCompilerPreset()] }), tailwindcss()],
  resolve: {
    alias: {
      "@": path.resolve(import.meta.dirname, "src"),
    },
    dedupe: ["react", "react-dom"],
  },
  server: {
    host: process.env.HERMES_WEB_HOST ?? "127.0.0.1",
    port: Number(process.env.HERMES_WEB_PORT ?? "5173"),
    proxy: {
      "/healthz": httpTarget,
      "/v1": httpTarget,
      "/api/ws": {
        target: wsTarget,
        ws: true,
      },
      "/ws": {
        target: wsTarget,
        ws: true,
      },
    },
  },
  build: {
    outDir: "dist",
    sourcemap: false,
    target: "es2022",
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (
            id.includes("@madronis/") ||
            id.includes("@radix-ui/") ||
            id.includes("lucide-react") ||
            id.includes("motion")
          ) {
            return "vendor-ui";
          }
          return undefined;
        },
      },
    },
  },
});
