// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { MemoryRouter } from "react-router";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { useSidebarStatus } from "@/hooks/useSidebarStatus";
import LogsPage from "./LogsPage";

const api = vi.hoisted(() => ({ getLogs: vi.fn(), getStatus: vi.fn() }));
vi.mock("@/lib/api", () => ({ api }));
vi.mock("@/contexts/usePageHeader", async () => {
  const { useState } = await import("react");
  return { usePageHeader: () => ({ setAfterTitle: () => undefined, setEnd: useState(() => (node: unknown) => { header = node; })[0] }) };
});
vi.mock("@/plugins", () => ({ PluginSlot: () => null }));

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
let header: unknown;
let root: Root;
let container: HTMLDivElement;

async function show(value: DocumentVisibilityState) {
  vi.spyOn(document, "visibilityState", "get").mockReturnValue(value);
  await act(async () => { document.dispatchEvent(new Event("visibilitychange")); });
}
const pass = (ms: number) => act(async () => { await vi.advanceTimersByTimeAsync(ms); });

beforeEach(() => {
  vi.useFakeTimers();
  vi.spyOn(document, "visibilityState", "get").mockReturnValue("visible");
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
});
afterEach(async () => {
  await act(async () => { root.unmount(); });
  container.remove();
  vi.useRealTimers();
  vi.restoreAllMocks();
});

it("the sidebar status stops in a hidden tab and is current as soon as it is shown", async () => {
  api.getStatus.mockResolvedValue({ active_sessions: 1 });
  function Sidebar() {
    const { status } = useSidebarStatus();
    return <p>{status.kind === "live" ? status.data.active_sessions : ""}</p>;
  }
  await act(async () => { root.render(<Sidebar />); });
  await show("hidden");
  const before = api.getStatus.mock.calls.length;
  api.getStatus.mockResolvedValue({ active_sessions: 2 });
  await pass(60_000);
  expect(api.getStatus).toHaveBeenCalledTimes(before);

  await show("visible");
  expect(container.textContent).toBe("2");
});

it("followed logs stop in a hidden tab and catch up as soon as it is shown", async () => {
  const log = ["line 1"];
  api.getLogs.mockImplementation(async () => ({ lines: [...log] }));
  await act(async () => { root.render(<MemoryRouter><LogsPage /></MemoryRouter>); });
  const headerRoot = createRoot(container.appendChild(document.createElement("div")));
  await act(async () => { headerRoot.render(header as React.ReactNode); });
  await act(async () => { container.querySelector<HTMLElement>("#logs-auto-refresh")!.click(); });
  await pass(5_000);
  await show("hidden");
  const before = api.getLogs.mock.calls.length;
  expect(before).toBe(2);
  log.push("line 2", "line 3");
  await pass(60_000);
  expect(api.getLogs).toHaveBeenCalledTimes(before);

  await show("visible");
  for (const line of log) expect(container.textContent).toContain(line);
  await act(async () => { headerRoot.unmount(); });
});
