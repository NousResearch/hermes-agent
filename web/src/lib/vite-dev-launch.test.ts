// The Vite dev server's own pages are fetchable by any local process: none carries the session
// token. A dev tab signs in through a one-use link the dev server prints to the developer's terminal.
import { createServer as createHttpServer, type Server } from "node:http";
import { createServer as createNetServer, type AddressInfo } from "node:net";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { networkInterfaces, tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { runInNewContext } from "node:vm";
import { afterAll, beforeAll, expect, it } from "vitest";
import { createLogger, createServer, type ViteDevServer } from "vite";

// A provisioned token need not look like a generated one.
const MARKER = "dev-provisioned.session<marker>";
const webRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
let backend: Server;

async function startVite(
  terminal: boolean,
  { host = "127.0.0.1", port = 0, token = MARKER }: { host?: string; port?: number; token?: string } = {},
): Promise<{ vite: ViteDevServer; origin: string; printed: string[] }> {
  const printed: string[] = [];
  const logger = createLogger("info");
  logger.info = (msg) => void printed.push(msg);
  logger.warn = (msg) => void printed.push(msg);
  const wasTTY = process.stdout.isTTY;
  Object.defineProperty(process.stdout, "isTTY", { configurable: true, value: terminal });
  process.env.HERMES_DASHBOARD_SESSION_TOKEN = token;
  try {
    const vite = await createServer({
      root: webRoot,
      configFile: path.join(webRoot, "vite.config.ts"),
      cacheDir: mkdtempSync(path.join(tmpdir(), "vite-dev-launch-")),
      customLogger: logger,
      server: { host, port, strictPort: port !== 0, watch: null, ws: false },
    });
    await vite.listen();
    const origin = `http://127.0.0.1:${(vite.httpServer!.address() as AddressInfo).port}`;
    return { vite, origin, printed };
  } finally {
    Object.defineProperty(process.stdout, "isTTY", { configurable: true, value: wasTTY });
    process.env.HERMES_DASHBOARD_SESSION_TOKEN = MARKER;
  }
}

const printedTicket = (printed: string[]) =>
  printed.join("\n").match(/\/__hermes\/dev-launch#ticket=([\w-]+)/)?.[1];

const redeem = (origin: string, ticket: string) =>
  fetch(`${origin}/__hermes/dev-session`, { method: "POST", headers: { Origin: origin, "X-Hermes-Dev-Ticket": ticket } });

beforeAll(async () => {
  backend = createHttpServer((_req, res) => res.end("<head></head><body>backend</body>"));
  await new Promise<void>((resolve) => backend.listen(0, "127.0.0.1", resolve));
  process.env.HERMES_DASHBOARD_SESSION_TOKEN = MARKER;
  process.env.HERMES_DASHBOARD_URL = `http://127.0.0.1:${(backend.address() as AddressInfo).port}`;
});

afterAll(async () => {
  await new Promise((resolve) => backend?.close(resolve));
  delete process.env.HERMES_DASHBOARD_SESSION_TOKEN;
  delete process.env.HERMES_DASHBOARD_URL;
});

it("signs a tab in once through the link printed to the terminal, and no page carries the token", async () => {
  const { vite, origin, printed } = await startVite(true);
  try {
    for (const page of ["/", "/sessions", "/__hermes/dev-launch"]) {
      const html = await (await fetch(`${origin}${page}`)).text();
      expect(html).not.toContain(MARKER);
      expect(html).not.toContain("__HERMES_SESSION_TOKEN__");
    }
    const link = printed.join("\n").match(/http:\/\/\S+\/__hermes\/dev-launch#ticket=[\w-]+/)?.[0];
    expect(link, printed.join("\n")).toBeTruthy();
    const url = new URL(link!);
    expect(url.origin).toBe(origin);
    const ticket = new URLSearchParams(url.hash.slice(1)).get("ticket")!;

    const post = (headers: Record<string, string>) =>
      fetch(`${origin}/__hermes/dev-session`, { method: "POST", headers });
    expect((await post({ Origin: origin })).status).toBe(403); // no ticket
    expect((await post({ Origin: "http://evil.example", "X-Hermes-Dev-Ticket": ticket })).status).toBe(403);
    expect((await fetch(`${origin}/__hermes/dev-session`, { headers: { "X-Hermes-Dev-Ticket": ticket } })).status)
      .toBe(403); // not a POST

    // The launch page's own script, as the browser runs it.
    const html = await (await fetch(`${origin}${url.pathname}`)).text();
    const script = html.match(/<script>([\s\S]*?)<\/script>/)![1];
    const saved: Record<string, string> = {};
    let navigated = "";
    let status = "";
    runInNewContext(script, {
      URLSearchParams,
      JSON,
      history: { replaceState() {} },
      location: { origin, pathname: url.pathname, hash: url.hash, replace: (to: string) => { navigated = to; } },
      fetch: (to: string, init: RequestInit) =>
        fetch(`${origin}${to}`, { ...init, headers: { ...(init.headers as Record<string, string>), Origin: origin } }),
      sessionStorage: { setItem: (key: string, value: string) => { saved[key] = value; } },
      document: { getElementById: () => ({ set textContent(value: string) { status = value; } }) },
    });
    await expect.poll(() => navigated || status).toBeTruthy();
    expect(status).toBe("");
    expect(navigated).toBe("/");
    expect(saved).toEqual({ [`hermes.webapp.session.v1:${JSON.stringify([origin, ""])}`]: MARKER });

    expect((await post({ Origin: origin, "X-Hermes-Dev-Ticket": ticket })).status).toBe(403); // one use
  } finally {
    await vite.close();
  }
}, 60_000);

it("prints no link when its output is not a terminal", async () => {
  const { vite, printed } = await startVite(false);
  try {
    expect(printed.join("\n")).not.toContain("dev-launch#ticket=");
    expect(printed.join("\n")).toContain("terminal");
  } finally {
    await vite.close();
  }
}, 60_000);

it("refuses to start with a file: token instead of serving the token file", async () => {
  // A token file the developer kept under a directory the dev server serves from disk.
  const tokenFile = path.join(webRoot, `dev-token-probe-${process.pid}.txt`);
  writeFileSync(tokenFile, `${MARKER}\n`, { mode: 0o600 });
  try {
    const port = await new Promise<number>((resolve) => {
      const probe = createNetServer().listen(0, "127.0.0.1", () => {
        const { port: free } = probe.address() as AddressInfo;
        probe.close(() => resolve(free));
      });
    });
    await expect(startVite(true, { host: "0.0.0.0", port, token: `file:${tokenFile}` }))
      .rejects.toThrow(/HERMES_DASHBOARD_SESSION_TOKEN is a file: path.*export the plain token value/);
    // No listener came up, so nothing can serve the token file.
    await expect(fetch(`http://127.0.0.1:${port}/${path.basename(tokenFile)}`)).rejects.toThrow();
  } finally {
    rmSync(tokenFile, { force: true });
  }
}, 60_000);

const lanAddress = Object.values(networkInterfaces()).flat()
  .find((nic) => nic && nic.family === "IPv4" && !nic.internal)?.address;

it.skipIf(!lanAddress)("exchanges the dev ticket only with a loopback peer, even on a wildcard bind", async () => {
  const { vite, origin, printed } = await startVite(true, { host: "0.0.0.0" });
  try {
    const ticket = printedTicket(printed)!;
    expect(ticket).toBeTruthy();
    const lan = origin.replace("127.0.0.1", lanAddress!);
    expect((await redeem(lan, ticket)).status).toBe(403);
    const local = await redeem(origin, ticket); // the refusal did not spend it
    expect(local.status).toBe(200);
    expect((await local.json()).token).toBe(MARKER);
  } finally {
    await vite.close();
  }
}, 60_000);
