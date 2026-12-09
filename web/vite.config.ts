import { defineConfig, type Plugin } from "vite";
import babel from "@rolldown/plugin-babel";
import react, { reactCompilerPreset } from "@vitejs/plugin-react";

/** React Compiler preset scoped to modules that can actually contain
 *  components/hooks (JSX syntax or a react-ish import). The preset's default
 *  code filter matches any PascalCase/use* declaration — effectively every TS
 *  module — which made the babel pass parse the whole codebase. */
function compilerPreset() {
  const preset = reactCompilerPreset();
  return {
    ...preset,
    rolldown: {
      ...preset.rolldown,
      filter: { ...preset.rolldown.filter, code: /\/>|<\/|from\s*['"][^'"]*react/ },
    },
  };
}
import tailwindcss from "@tailwindcss/vite";
import path from "path";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const configDir: string = fileURLToPath(new URL(".", import.meta.url));

const BACKEND = process.env.HERMES_DASHBOARD_URL ?? "http://127.0.0.1:9119";

/**
 * The Vite dev server serves its own `index.html`, so the SPA needs the running
 * backend's session token from somewhere else: no backend page carries it. Start
 * the backend with `HERMES_DASHBOARD_SESSION_TOKEN=<token>` (or `file:<path>`)
 * and give the dev server the same variable; this plugin injects it. The other
 * bootstrap values (no credential among them) still come from the backend's
 * `index.html`. No-op in production builds.
 */
function devSessionToken(): string {
  const value = process.env.HERMES_DASHBOARD_SESSION_TOKEN ?? "";
  if (!value.startsWith("file:")) return value;
  try {
    return readFileSync(value.slice("file:".length), "utf8").trim();
  } catch {
    return "";
  }
}

function hermesDevToken(): Plugin {
  const EMBEDDED_RE =
    /window\.__HERMES_DASHBOARD_EMBEDDED_CHAT__\s*=\s*(true|false)/;
  const INITIAL_PROFILE_RE =
    /window\.__HERMES_INITIAL_PROFILE__\s*=\s*("(?:\\.|[^"\\])*")/;

  return {
    name: "hermes:dev-session-token",
    apply: "serve",
    async transformIndexHtml() {
      const token = devSessionToken();
      if (!token) {
        console.warn(
          `[hermes] HERMES_DASHBOARD_SESSION_TOKEN is not set — start the backend ` +
            `and this dev server with the same value. /api calls will 401.`,
        );
        return;
      }
      try {
        const res = await fetch(BACKEND, { headers: { accept: "text/html" } });
        const html = await res.text();
        const embeddedMatch = html.match(EMBEDDED_RE);
        const embeddedJs = embeddedMatch ? embeddedMatch[1] : "true";
        const initialProfileMatch = html.match(INITIAL_PROFILE_RE);
        const initialProfileJs = initialProfileMatch?.[1] ?? '""';
        return [
          {
            tag: "script",
            injectTo: "head",
            children:
              `window.__HERMES_SESSION_TOKEN__=${JSON.stringify(token).replace(/</g, "\\u003c")};` +
              `window.__HERMES_DASHBOARD_EMBEDDED_CHAT__=${embeddedJs};` +
              `window.__HERMES_INITIAL_PROFILE__=${initialProfileJs};`,
          },
        ];
      } catch (err) {
        console.warn(
          `[hermes] Dashboard at ${BACKEND} unreachable — ` +
            `start it with \`hermes dashboard\` or set HERMES_DASHBOARD_URL. ` +
            `(${(err as Error).message})`,
        );
      }
    },
  };
}

export default defineConfig({
  css: {
    // Tailwind runs through its Vite plugin. Keep unrelated ancestor PostCSS
    // configs (including BOM-marked JSON) out of this build.
    postcss: { plugins: [] },
  },
  plugins: [
    react(),
    // Babel resolves the compiler preset's plugin from its cwd; builders run Vite from the
    // checkout root, where only this workspace's node_modules has it.
    babel({ cwd: configDir, presets: [compilerPreset()] }),
    tailwindcss(),
    hermesDevToken(),
  ],
  resolve: {
    alias: {
      "@": path.resolve(configDir, "./src"),
      "@hermes/shared": path.resolve(configDir, "../apps/shared/src"),
    },
    // When @nous-research/ui is symlinked via `file:../../design-language`,
    // Node's module resolution would pick up shared deps from
    // design-language/node_modules/*, giving us two copies + breaking
    // hooks (useRef-of-null), webgl contexts, etc. Force everything that
    // exists in BOTH places to use the dashboard's copy.
    //
    // Don't list packages here that only exist in the DS (nanostores,
    // @nanostores/react) — Vite dedupe errors out when it can't find
    // them at the project root.
    dedupe: [
      "react",
      "react-dom",
      "@react-three/fiber",
      "@observablehq/plot",
      "three",
      "leva",
      "gsap",
    ],
  },
  build: {
    outDir: "../hermes_cli/web_dist",
    emptyOutDir: true,
    // Shell stays a bit over Vite's 500 kB default after vendor splits;
    // page/xterm chunks load on demand. Keep a modest ceiling so a true
    // regression still warns.
    chunkSizeWarningLimit: 600,
    // Split heavy vendors so the first dashboard paint does not download
    // xterm/three/plot/etc. until a route actually needs them. Lazy page
    // imports in App.tsx create the route boundaries; these groups keep
    // shared node_modules out of every page chunk.
    rolldownOptions: {
      output: {
        codeSplitting: {
          minSize: 20_000,
          groups: [
            {
              name: "react-vendor",
              test: /node_modules[\\/](react|react-dom|scheduler|react-router|react-router)([\\/]|$)/,
            },
            {
              name: "xterm",
              test: /node_modules[\\/]@xterm[\\/]/,
            },
            {
              name: "three",
              test: /node_modules[\\/](three|@react-three)([\\/]|$)/,
            },
            {
              name: "plot",
              test: /node_modules[\\/]@observablehq[\\/]plot([\\/]|$)/,
            },
            {
              name: "motion",
              test: /node_modules[\\/](motion|framer-motion)([\\/]|$)/,
            },
            {
              name: "ui",
              test: /node_modules[\\/]@nous-research[\\/]ui([\\/]|$)/,
            },
            {
              name: "vendor",
              test: /node_modules[\\/]/,
            },
          ],
        },
      },
    },
  },
  server: {
    // Everything the dev page loads is same-origin. Vite's default CORS
    // grants every localhost port, which would let another local page read
    // the session token hermesDevToken() injects into index.html.
    cors: false,
    proxy: {
      "/api": {
        target: BACKEND,
        ws: true,
        // No changeOrigin or Origin rewrite: the backend admits a WebSocket
        // whose Origin names the Host it was sent to, and the dev page's own
        // upgrades arrive that way however BACKEND is reached (port forwards
        // included). The backend trusts no fixed dev port.
      },
      // Same host as `hermes dashboard` must serve these; Vite has no
      // dashboard-plugins/* files, so without this, plugin scripts 404
      // or receive index.html in dev.
      "/dashboard-plugins": BACKEND,
    },
  },
});
