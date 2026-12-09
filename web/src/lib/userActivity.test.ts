// @vitest-environment jsdom
/**
 * `X-Hermes-User-Active` tells a gated auth provider with a sliding idle timeout that a
 * request follows real user interaction. Background polling must not carry it, or an idle
 * browser would never time out.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { fetchJSON } from "./api";
import { isUserRecentlyActive, USER_ACTIVE_HEADER } from "./userActivity";

const T0 = Date.UTC(2026, 0, 6, 12, 0, 0);

/** The dashboard's jsdom suite runs on an opaque origin, where `localStorage` is not exposed. */
function storageStub(): Storage {
  const data = new Map<string, string>();
  return {
    get length() {
      return data.size;
    },
    clear: () => data.clear(),
    getItem: (key: string) => data.get(key) ?? null,
    key: (index: number) => [...data.keys()][index] ?? null,
    removeItem: (key: string) => data.delete(key),
    setItem: (key: string, value: string) => void data.set(key, String(value)),
  } as unknown as Storage;
}

function sentHeaders(fetchMock: ReturnType<typeof vi.fn>): Headers {
  const init = fetchMock.mock.calls.at(-1)?.[1] as RequestInit | undefined;
  return init?.headers as Headers;
}

describe("X-Hermes-User-Active", () => {
  const fetchMock = vi.fn(async () => new Response("{}", { status: 200 }));

  beforeEach(() => {
    vi.useFakeTimers({ now: T0 });
    vi.stubGlobal("localStorage", storageStub());
    fetchMock.mockClear();
    vi.stubGlobal("fetch", fetchMock);
    Object.defineProperty(window, "__HERMES_SESSION_TOKEN__", {
      configurable: true,
      value: "test-token",
      writable: true,
    });
    Object.defineProperty(window, "__HERMES_AUTH_REQUIRED__", {
      configurable: true,
      value: false,
      writable: true,
    });
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it("rides only the requests that follow a real interaction", async () => {
    expect(isUserRecentlyActive()).toBe(false);
    await fetchJSON("/api/poll");
    expect(sentHeaders(fetchMock).has(USER_ACTIVE_HEADER)).toBe(false);

    window.dispatchEvent(new KeyboardEvent("keydown"));
    await fetchJSON("/api/poll");
    expect(sentHeaders(fetchMock).get(USER_ACTIVE_HEADER)).toBe("1");
  });

  it("is gone again once the interaction is older than the freshness window", async () => {
    window.dispatchEvent(new KeyboardEvent("keydown"));
    vi.setSystemTime(T0 + 61_000);
    await fetchJSON("/api/poll");
    expect(sentHeaders(fetchMock).has(USER_ACTIVE_HEADER)).toBe(false);
  });
});
