// The Vite dev server's own index.html is a page any local process can fetch: it must carry no
// session token, and a dev tab signs in through the backend's launch link on the dev origin.
import { createServer as createHttpServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { afterAll, beforeAll, expect, it } from "vitest";
import { createServer, type ViteDevServer } from "vite";

const MARKER = "dev-provisioned-session-marker";
const webRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
let backend: Server;
let vite: ViteDevServer;
let origin = "";

beforeAll(async () => {
  backend = createHttpServer((req, res) => {
    res.setHeader("content-type", "text/html");
    res.end(req.url?.startsWith("/webapp/launch") ? "launch-fixture" : "<head></head><body>backend</body>");
  });
  await new Promise<void>((resolve) => backend.listen(0, "127.0.0.1", resolve));
  process.env.HERMES_DASHBOARD_SESSION_TOKEN = MARKER;
  process.env.HERMES_DASHBOARD_URL = `http://127.0.0.1:${(backend.address() as AddressInfo).port}`;
  vite = await createServer({
    root: webRoot,
    configFile: path.join(webRoot, "vite.config.ts"),
    cacheDir: mkdtempSync(path.join(tmpdir(), "vite-dev-bootstrap-")),
    logLevel: "silent",
    server: { host: "127.0.0.1", port: 0, watch: null, ws: false },
  });
  await vite.listen();
  origin = `http://127.0.0.1:${(vite.httpServer!.address() as AddressInfo).port}`;
}, 60_000);

afterAll(async () => {
  await vite?.close();
  await new Promise((resolve) => backend?.close(resolve));
  delete process.env.HERMES_DASHBOARD_SESSION_TOKEN;
  delete process.env.HERMES_DASHBOARD_URL;
});

it("serves an index.html without the session token to an unauthenticated caller", async () => {
  const page = await fetch(`${origin}/`);
  const html = await page.text();
  expect(page.status).toBe(200);
  expect(html).not.toContain(MARKER);
  expect(html).not.toContain("__HERMES_SESSION_TOKEN__");
});

it("proxies the launch-link handoff to the backend", async () => {
  const launch = await fetch(`${origin}/webapp/launch`);
  expect(await launch.text()).toBe("launch-fixture");
});
