// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  api,
  authedFetch,
  buildWsUrl,
  fetchJSON,
  getManagementProfile,
  setManagementProfile,
} from "./api";

const reloadMocks = vi.hoisted(() => ({
  attemptDashboardTokenReloadOnce: vi.fn(() => false),
  clearDashboardTokenReloadAttempt: vi.fn(),
}));

vi.mock("./dashboard-auth-reload", () => ({
  attemptDashboardTokenReloadOnce: reloadMocks.attemptDashboardTokenReloadOnce,
  clearDashboardTokenReloadAttempt: reloadMocks.clearDashboardTokenReloadAttempt,
}));

const SESSION_HEADER = "X-Hermes-Session-Token";

beforeEach(() => {
  reloadMocks.attemptDashboardTokenReloadOnce.mockReset();
  reloadMocks.attemptDashboardTokenReloadOnce.mockReturnValue(false);
  reloadMocks.clearDashboardTokenReloadAttempt.mockReset();

  Object.defineProperty(window, "__HERMES_SESSION_TOKEN__", {
    configurable: true,
    value: "stale-token",
    writable: true,
  });
  Object.defineProperty(window, "__HERMES_AUTH_REQUIRED__", {
    configurable: true,
    value: false,
    writable: true,
  });
});

afterEach(() => {
  setManagementProfile("");
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

function jsonFetchMock(body: unknown = { ok: true }) {
  return vi.fn<typeof fetch>(
    async () =>
      new Response(JSON.stringify(body), {
        headers: { "Content-Type": "application/json" },
        status: 200,
      }),
  );
}

describe("fetchJSON", () => {
  it("tries the one-shot reload path for loopback 401s", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => ({
        clone: () => ({
          json: async () => ({}),
        }),
        ok: false,
        status: 401,
        statusText: "Unauthorized",
        text: async () => "Unauthorized",
      })),
    );
    reloadMocks.attemptDashboardTokenReloadOnce.mockReturnValue(true);

    const pending = fetchJSON("/api/status");
    await expect(Promise.race([pending, Promise.resolve("pending")])).resolves.toBe(
      "pending",
    );

    expect(reloadMocks.attemptDashboardTokenReloadOnce).toHaveBeenCalledTimes(1);
    expect(reloadMocks.clearDashboardTokenReloadAttempt).not.toHaveBeenCalled();
  });

  it("clears the reload latch after a successful response", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => ({
        json: async () => ({ ok: true }),
        ok: true,
        status: 200,
      })),
    );

    await expect(fetchJSON("/api/status")).resolves.toEqual({ ok: true });

    expect(reloadMocks.clearDashboardTokenReloadAttempt).toHaveBeenCalledTimes(1);
  });

  it("keeps the reload latch when the page carries no session token", async () => {
    // The gateway's own listener withholds the session token from the page: no
    // token exists, protected /api calls 401, and a reload cannot mint one. A
    // 2xx (e.g. /api/status) must not re-arm the one-shot reload there, or the
    // two interleave into an endless reload loop.
    Object.defineProperty(window, "__HERMES_SESSION_TOKEN__", {
      configurable: true,
      value: "",
      writable: true,
    });
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => ({
        json: async () => ({ ok: true }),
        ok: true,
        status: 200,
      })),
    );

    await expect(fetchJSON("/api/status")).resolves.toEqual({ ok: true });

    expect(reloadMocks.clearDashboardTokenReloadAttempt).not.toHaveBeenCalled();
  });
});

describe("api.getModelOptions", () => {

  it("keeps explicit profile scoping when refreshing", async () => {
    vi.stubGlobal("window", {});

    const fetchMock = jsonFetchMock({ providers: [] });
    vi.stubGlobal("fetch", fetchMock);

    await api.getModelOptions({ profile: "default", refresh: true });

    expect(fetchMock).toHaveBeenCalledWith(
      "/api/model/options?profile=default&refresh=1&include_unconfigured=1",
      expect.objectContaining({ credentials: "include" }),
    );
  });
});

describe("api.getSessions internal runs (#172287)", () => {
  it("asks for internal runs only when the caller opts in", async () => {
    vi.stubGlobal("window", {});
    const fetchMock = jsonFetchMock({ sessions: [], total: 0, limit: 20, offset: 0 });
    vi.stubGlobal("fetch", fetchMock);

    await api.getSessions(20, 0, { profile: "default", excludeSources: ["cron"] });
    await api.getSessions(20, 0, { profile: "default", excludeSources: ["cli", "telegram"], includeInternal: true });

    const urls = fetchMock.mock.calls.map(([url]) => String(url));
    expect(urls[0]).not.toContain("include_internal");
    expect(urls[1]).toContain("exclude_sources=cli%2Ctelegram");
    expect(urls[1]).toContain("include_internal=1");
  });
});

describe("management profile scope", () => {
  it("sends explicit WhatsApp re-pair consent to the selected profile", async () => {
    const fetchMock = jsonFetchMock({ pairing_id: "fresh", status: "starting" });
    vi.stubGlobal("fetch", fetchMock);
    setManagementProfile("worker");

    await api.startWhatsAppOnboarding({ mode: "bot", reset_session: true });

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/messaging/whatsapp/onboarding/start?profile=worker");
    expect(JSON.parse(String(init?.body))).toEqual({ mode: "bot", reset_session: true });
  });

  // Every family whose routes write into a named profile's home must carry the
  // scope; an unprofiled request 400s on a host that merely HAS a second profile.
  it.each([
    "/api/credentials/pool/anthropic/0",
    "/api/dashboard/plugin-providers",
    "/api/model/recommended-default",
    "/api/local-models",
    "/api/ops/restart",
  ])("scopes %s to the selected management profile", async (path) => {
    vi.stubGlobal("window", {});
    const fetchMock = jsonFetchMock();
    vi.stubGlobal("fetch", fetchMock);
    setManagementProfile("worker");

    await fetchJSON(path, { method: "POST" });

    expect(fetchMock.mock.calls[0][0]).toBe(`${path}?profile=worker`);
  });

  it("leaves endpoints outside the scoped families alone", async () => {
    vi.stubGlobal("window", {});
    const fetchMock = jsonFetchMock();
    vi.stubGlobal("fetch", fetchMock);
    setManagementProfile("worker");

    await fetchJSON("/api/sessions");

    expect(fetchMock.mock.calls[0][0]).toBe("/api/sessions");
  });

  it("falls back to the profile this backend serves when nothing is selected", async () => {
    vi.stubGlobal("window", { __HERMES_DASHBOARD_PROFILE__: "served" });
    const fetchMock = jsonFetchMock();
    vi.stubGlobal("fetch", fetchMock);
    setManagementProfile("");

    expect(getManagementProfile()).toBe("served");

    await fetchJSON("/api/credentials/pool/anthropic/0", { method: "DELETE" });

    expect(fetchMock.mock.calls[0][0]).toBe(
      "/api/credentials/pool/anthropic/0?profile=served",
    );
  });

  it("keeps the selected profile ahead of the serving profile", async () => {
    vi.stubGlobal("window", { __HERMES_DASHBOARD_PROFILE__: "served" });
    const fetchMock = jsonFetchMock();
    vi.stubGlobal("fetch", fetchMock);
    setManagementProfile("worker");

    expect(getManagementProfile()).toBe("worker");

    await fetchJSON("/api/credentials/pool/anthropic/0", { method: "DELETE" });

    expect(fetchMock.mock.calls[0][0]).toBe(
      "/api/credentials/pool/anthropic/0?profile=worker",
    );
  });

  it("names no profile at all when neither a selection nor a serving profile exists", async () => {
    vi.stubGlobal("window", {});
    const fetchMock = jsonFetchMock();
    vi.stubGlobal("fetch", fetchMock);
    setManagementProfile("");

    expect(getManagementProfile()).toBe("");

    await fetchJSON("/api/credentials/pool/anthropic/0", { method: "DELETE" });

    expect(fetchMock.mock.calls[0][0]).toBe("/api/credentials/pool/anthropic/0");
  });

  it.each([
    ["/api/ops/backup/download", "/api/ops/backup/download?profile=worker"],
    ["/api/ops/backup/download?full=1", "/api/ops/backup/download?full=1&profile=worker"],
    ["/api/ops/backup/download?profile=other", "/api/ops/backup/download?profile=other"],
    ["/api/sessions/abc/export", "/api/sessions/abc/export"],
  ])(
    "authedFetch resolves %s through the same management scope",
    async (path, expected) => {
      vi.stubGlobal("window", {});
      const fetchMock = vi.fn<typeof fetch>(async () => new Response("binary"));
      vi.stubGlobal("fetch", fetchMock);
      setManagementProfile("worker");

      await authedFetch(path);

      expect(fetchMock.mock.calls[0][0]).toBe(expected);
    },
  );
});

describe("plugin SDK calls follow the selected profile (PLG-3)", () => {
  // A plugin's bundle is the selected profile's copy; its backend calls must name that
  // profile too, or they reach the launch profile's handlers (or 404 for a secondary-only one).
  it.each([
    ["fetchJSON", fetchJSON],
    ["authedFetch", authedFetch],
  ] as const)("%s scopes /api/plugins/ to the selected profile", async (_name, helper) => {
    vi.stubGlobal("window", {});
    const fetchMock = jsonFetchMock();
    vi.stubGlobal("fetch", fetchMock);
    setManagementProfile("beta");

    await helper("/api/plugins/kanban/board?id=1");
    await helper("/api/plugins/kanban/board?profile=alpha");

    expect(fetchMock.mock.calls.map((c) => c[0])).toEqual([
      "/api/plugins/kanban/board?id=1&profile=beta",
      "/api/plugins/kanban/board?profile=alpha",
    ]);
  });

  it("buildWsUrl names the selected profile on a plugin socket only", async () => {
    vi.stubGlobal("window", {
      __HERMES_SESSION_TOKEN__: "tok",
      location: { protocol: "http:", host: "127.0.0.1:9119" },
    });
    setManagementProfile("beta");
    const query = async (path: string, params?: Record<string, string>) =>
      new URL(await buildWsUrl(path, params)).searchParams;

    const plugin = await query("/api/plugins/kanban/events", { board: "b" });
    expect([plugin.get("board"), plugin.getAll("profile"), plugin.get("token")]).toEqual([
      "b", ["beta"], "tok",
    ]);
    expect((await query("/api/plugins/kanban/events", { profile: "alpha" })).getAll("profile")).toEqual(["alpha"]);
    expect((await query("/api/events")).has("profile")).toBe(false);
  });
});

describe("api OAuth helpers", () => {
  it("starts OAuth login in gated mode without requiring an injected session token", async () => {
    vi.stubGlobal("window", { __HERMES_AUTH_REQUIRED__: true });
    const fetchMock = jsonFetchMock({
      flow: "device_code",
      session_id: "oauth-session",
    });
    vi.stubGlobal("fetch", fetchMock);

    await api.startOAuthLogin("openai-codex");

    expect(fetchMock).toHaveBeenCalledWith(
      "/api/providers/oauth/openai-codex/start",
      expect.objectContaining({
        body: "{}",
        credentials: "include",
        method: "POST",
      }),
    );
    const headers = fetchMock.mock.calls[0][1]?.headers as Headers;
    expect(headers.get("Content-Type")).toBe("application/json");
    expect(headers.has(SESSION_HEADER)).toBe(false);
  });

  it("still sends the injected session token for OAuth login in loopback mode", async () => {
    vi.stubGlobal("window", { __HERMES_SESSION_TOKEN__: "loopback-token" });
    const fetchMock = jsonFetchMock({
      flow: "device_code",
      session_id: "oauth-session",
    });
    vi.stubGlobal("fetch", fetchMock);

    await api.startOAuthLogin("openai-codex");

    const headers = fetchMock.mock.calls[0][1]?.headers as Headers;
    expect(headers.get(SESSION_HEADER)).toBe("loopback-token");
  });

  it("runs provider auth mutations in gated mode via cookie auth", async () => {
    vi.stubGlobal("window", { __HERMES_AUTH_REQUIRED__: true });
    const fetchMock = jsonFetchMock({ ok: true });
    vi.stubGlobal("fetch", fetchMock);

    await api.disconnectOAuthProvider("anthropic");
    await api.submitOAuthCode("anthropic", "oauth-session", "code-123");
    await api.cancelOAuthSession("oauth-session");
    await api.revealEnvVar("OPENAI_API_KEY");

    for (const call of fetchMock.mock.calls) {
      const init = call[1] as RequestInit;
      expect(init.credentials).toBe("include");
      expect((init.headers as Headers).has(SESSION_HEADER)).toBe(false);
    }
  });

  it("keeps every OAuth operation on the selected management profile", async () => {
    vi.stubGlobal("window", {});
    const fetchMock = jsonFetchMock({
      flow: "device_code",
      session_id: "oauth-session",
    });
    vi.stubGlobal("fetch", fetchMock);
    setManagementProfile("worker");

    await api.getOAuthProviders();
    await api.disconnectOAuthProvider("anthropic");
    await api.startOAuthLogin("openai-codex");
    await api.submitOAuthCode("anthropic", "oauth-session", "code-123");
    await api.pollOAuthSession("anthropic", "oauth-session");
    await api.cancelOAuthSession("oauth-session");

    expect(fetchMock.mock.calls.map(([url]) => url)).toEqual([
      "/api/providers/oauth?profile=worker",
      "/api/providers/oauth/anthropic?profile=worker",
      "/api/providers/oauth/openai-codex/start?profile=worker",
      "/api/providers/oauth/anthropic/submit?profile=worker",
      "/api/providers/oauth/anthropic/poll/oauth-session?profile=worker",
      "/api/providers/oauth/sessions/oauth-session?profile=worker",
    ]);
  });
});

describe("api.getAuthMe loopback contract", () => {
  it("accepts a token-authenticated synthetic loopback identity", async () => {
    vi.stubGlobal("window", { __HERMES_SESSION_TOKEN__: "loopback-token" });
    const identity = {
      display_name: "Local",
      email: "",
      expires_at: 0,
      org_id: "",
      provider: "loopback",
      user_id: "local",
    };
    const fetchMock = jsonFetchMock(identity);
    vi.stubGlobal("fetch", fetchMock);

    await expect(api.getAuthMe()).resolves.toEqual(identity);

    const init = fetchMock.mock.calls[0][1] as RequestInit;
    expect((init.headers as Headers).get(SESSION_HEADER)).toBe("loopback-token");
  });
});

describe("session token stays on the dashboard origin", () => {
  const foreign = [
    "https://evil.example/x.png",
    "//evil.example/x.png",
    "http://localhost:1/api/status", // same host, other port: another origin
  ];

  it.each(foreign)("fetchJSON and authedFetch refuse %s without calling fetch", async (url) => {
    const fetchMock = jsonFetchMock();
    vi.stubGlobal("fetch", fetchMock);

    await expect(authedFetch(url)).rejects.toThrow(/Refusing to send the Hermes session/);
    await expect(fetchJSON(url)).rejects.toThrow(/Refusing to send the Hermes session/);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("relative and same-origin absolute URLs still carry the token", async () => {
    window.__HERMES_SESSION_TOKEN__ = "live-token";
    const fetchMock = jsonFetchMock();
    vi.stubGlobal("fetch", fetchMock);
    const own = `${window.location.origin}/api/plugins/demo/blob`;

    await authedFetch("/api/plugins/demo/blob", { mode: "cors" });
    await authedFetch(own);
    await fetchJSON("/api/plugins/demo/data", { mode: "no-cors" });

    expect(fetchMock.mock.calls.map(([url]) => url)).toEqual([
      "/api/plugins/demo/blob",
      own,
      "/api/plugins/demo/data",
    ]);
    for (const [, init] of fetchMock.mock.calls) {
      expect((init?.headers as Headers | undefined)?.get(SESSION_HEADER)).toBe("live-token");
      expect(init?.credentials).toBe("include");
      // Pinned after the caller's init: the browser then refuses cross-origin
      // redirects and off-origin <base href> resolution the URL check can't see.
      expect(init?.mode).toBe("same-origin");
    }
  });
});
