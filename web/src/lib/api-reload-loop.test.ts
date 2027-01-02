// @vitest-environment jsdom
//
// fetchJSON against the real one-shot reload latch (``dashboard-auth-reload``
// is not mocked here) and the real ``sessionStorage``, which is what survives
// a page reload in a browser tab. Only ``location.reload`` is replaced.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { fetchJSON } from "./api";
import { ApiError } from "./api-error";

const reload = vi.fn();

function setToken(value: string) {
  Object.defineProperty(window, "__HERMES_SESSION_TOKEN__", {
    configurable: true,
    value,
    writable: true,
  });
}

/** /api/status answers 200 to anyone; every other route wants the token. */
function stubBackend(validToken: () => string | null) {
  vi.stubGlobal(
    "fetch",
    vi.fn<typeof fetch>(async (input, init) => {
      const open = String(input).includes("/api/status");
      const sent = new Headers(init?.headers).get("X-Hermes-Session-Token");
      const ok = open || (sent !== null && sent === validToken());
      return new Response(JSON.stringify(ok ? { ok: true } : { detail: "Unauthorized" }), {
        headers: { "Content-Type": "application/json" },
        status: ok ? 200 : 401,
      });
    }),
  );
}

/** How a request ended: a value, an error, or never (the page is reloading). */
async function outcome(request: Promise<unknown>): Promise<unknown> {
  const pending = Symbol("pending");
  const settled = request.catch((err: unknown) => err);
  return Promise.race([
    settled,
    new Promise((resolve) => setTimeout(resolve, 20, pending)),
  ]).then((value) => (value === pending ? "reloading" : value));
}

beforeEach(() => {
  reload.mockReset();
  window.sessionStorage.clear();
  vi.stubGlobal("location", {
    assign: vi.fn(),
    href: window.location.href,
    origin: window.location.origin,
    pathname: "/sessions",
    reload,
    search: "",
  });
  Object.defineProperty(window, "__HERMES_AUTH_REQUIRED__", {
    configurable: true,
    value: false,
    writable: true,
  });
  vi.spyOn(console, "warn").mockImplementation(() => {});
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("fetchJSON and the token reload latch", () => {
  it("does not reload over and over on a page that was served no token", async () => {
    setToken("");
    stubBackend(() => null);

    const sessions: unknown[] = [];
    // Each pass is one page load: the open route answers first, then a
    // protected one. The latch lives in sessionStorage, so it carries over.
    for (let load = 0; load < 4; load += 1) {
      await expect(fetchJSON("/api/status")).resolves.toEqual({ ok: true });
      sessions.push(await outcome(fetchJSON("/api/sessions")));
    }

    expect(reload.mock.calls.length).toBeLessThanOrEqual(1);
    // Once the latch holds, the 401 reaches the caller as an error to show.
    const last = sessions[sessions.length - 1];
    expect(last).toBeInstanceOf(ApiError);
    expect((last as ApiError).status).toBe(401);
  });

  it("still reloads once for a stale token, and a later 2xx re-arms it", async () => {
    let valid = "fresh-token";
    setToken("stale-token");
    stubBackend(() => valid);

    expect(await outcome(fetchJSON("/api/sessions"))).toBe("reloading");
    expect(reload).toHaveBeenCalledTimes(1);
    // The latch holds: a second 401 in the same tab is an error, not a reload.
    expect(await outcome(fetchJSON("/api/sessions"))).toBeInstanceOf(ApiError);
    expect(reload).toHaveBeenCalledTimes(1);

    // The reloaded page carries the current token; its first 2xx re-arms.
    setToken("fresh-token");
    await expect(fetchJSON("/api/sessions")).resolves.toEqual({ ok: true });

    // The server restarts again: the tab's token is stale once more.
    valid = "newer-token";
    expect(await outcome(fetchJSON("/api/sessions"))).toBe("reloading");
    expect(reload).toHaveBeenCalledTimes(2);
  });
});
