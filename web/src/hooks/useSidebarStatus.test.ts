// @vitest-environment jsdom
import { act, createElement } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "@/lib/api";
import type { StatusResponse } from "@/lib/api";
import { ApiError } from "@/lib/api-error";
import { useSidebarStatus, type SidebarStatus } from "./useSidebarStatus";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

vi.mock("@/lib/api", () => ({
  api: { getStatus: vi.fn() },
}));

function makeStatus(version: string, activeSessions = 2): StatusResponse {
  return {
    active_sessions: activeSessions,
    config_path: "/tmp/config.yaml",
    config_version: 1,
    env_path: "/tmp/.env",
    gateway_exit_reason: null,
    gateway_health_url: null,
    gateway_pid: 123,
    gateway_platforms: {},
    gateway_running: true,
    gateway_state: "running",
    gateway_updated_at: null,
    hermes_home: "/tmp/hermes",
    latest_config_version: 1,
    release_date: "2026-12-31",
    version,
  };
}

function Harness({
  onRender,
}: {
  onRender: (value: SidebarStatus, retry: () => void) => void;
}) {
  const value = useSidebarStatus();
  onRender(value.status, value.retry);
  return null;
}

describe("useSidebarStatus", () => {
  let container: HTMLDivElement;
  let root: Root;
  let current: SidebarStatus;
  let retry: () => void;

  beforeEach(() => {
    vi.useFakeTimers();
    vi.spyOn(document, "visibilityState", "get").mockReturnValue("visible");
    vi.mocked(api.getStatus).mockReset();
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => {
      root.unmount();
    });
    container.remove();
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  async function renderHook() {
    await act(async () => {
      root.render(
        createElement(Harness, {
          onRender(value: SidebarStatus, nextRetry: () => void) {
            current = value;
            retry = nextRetry;
          },
        }),
      );
    });
  }

  async function advancePoll(ms = 10_000) {
    await act(async () => {
      await vi.advanceTimersByTimeAsync(ms);
    });
  }

  it("stays live on first network failure, flips unreachable with lastData on second, and recovers automatically", async () => {
    const initial = makeStatus("1.0.0", 3);
    const recovered = makeStatus("1.0.1", 4);
    vi.mocked(api.getStatus)
      .mockResolvedValueOnce(initial)
      .mockRejectedValueOnce(new ApiError("unreachable", { status: 0, body: "TypeError: Failed to fetch", url: "/api/status" }))
      .mockRejectedValueOnce(new ApiError("unreachable", { status: 0, body: "TypeError: Failed to fetch", url: "/api/status" }))
      .mockResolvedValueOnce(recovered);

    await renderHook();
    expect(current).toEqual({ kind: "live", data: initial });

    await advancePoll();
    expect(current).toEqual({ kind: "live", data: initial });

    await advancePoll();
    expect(current).toEqual({ kind: "unreachable", lastData: initial });

    await advancePoll();
    expect(current).toEqual({ kind: "live", data: recovered });
  });

  it("classifies HTTP errors from a responding backend as error rather than unreachable", async () => {
    const initial = makeStatus("1.0.0", 1);
    const recovered = makeStatus("1.0.0", 2);
    const httpErr = new ApiError("Internal Server Error", { status: 500, body: "boom", url: "/api/status" });
    vi.mocked(api.getStatus)
      .mockResolvedValueOnce(initial)
      .mockRejectedValueOnce(httpErr)
      .mockRejectedValueOnce(httpErr)
      .mockResolvedValueOnce(recovered);

    await renderHook();
    expect(current).toEqual({ kind: "live", data: initial });

    await advancePoll();
    expect(current).toEqual({ kind: "live", data: initial });

    await advancePoll();
    expect(current).toEqual({ kind: "error", lastData: initial });

    await advancePoll();
    expect(current).toEqual({ kind: "live", data: recovered });
  });

  it("forces an immediate poll and recovers when retry is called", async () => {
    const recovered = makeStatus("2.0.0", 5);
    vi.mocked(api.getStatus)
      .mockRejectedValueOnce(new Error("first"))
      .mockRejectedValueOnce(new Error("second"))
      .mockResolvedValueOnce(recovered);

    await renderHook();
    expect(current.kind).toBe("loading");

    await advancePoll();
    expect(current).toEqual({ kind: "unreachable", lastData: null });

    await act(async () => {
      retry();
    });
    expect(current).toEqual({ kind: "live", data: recovered });
  });

  it("stops polling while the tab is hidden and refreshes immediately when shown", async () => {
    vi.mocked(api.getStatus).mockResolvedValue(makeStatus("1.0.0", 1));
    await renderHook();

    vi.spyOn(document, "visibilityState", "get").mockReturnValue("hidden");
    await act(async () => {
      document.dispatchEvent(new Event("visibilitychange"));
    });
    const before = vi.mocked(api.getStatus).mock.calls.length;
    vi.mocked(api.getStatus).mockResolvedValue(makeStatus("1.0.0", 9));
    await advancePoll(60_000);
    expect(api.getStatus).toHaveBeenCalledTimes(before);

    vi.spyOn(document, "visibilityState", "get").mockReturnValue("visible");
    await act(async () => {
      document.dispatchEvent(new Event("visibilitychange"));
    });
    expect(current).toEqual({ kind: "live", data: makeStatus("1.0.0", 9) });
  });
});
