// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { MaintenancePanel } from "./MaintenancePanel";

const apiMocks = vi.hoisted(() => ({
  getSessionMaintenance: vi.fn(),
  discardStuckTurn: vi.fn(),
}));

vi.mock("@/lib/api", () => ({ api: apiMocks }));

const STUCK = {
  session_id: "local-64500b3f",
  title: "Wedged chat",
  source: "local",
  queued: 2,
  stuck: 1,
  admissions: [
    {
      admission_id: "a3dfb44e000000000000000000000000",
      short_id: "a3dfb44e",
      seq: 7,
      text: "the lost question",
      execution_generation: 3,
    },
  ],
};

let container: HTMLDivElement;
let root: Root;
(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

async function waitFor(cond: () => boolean, timeoutMs = 5000) {
  const start = Date.now();
  while (!cond()) {
    if (Date.now() - start > timeoutMs) throw new Error("waitFor: condition never became true");
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 20));
    });
  }
}

function button(text: string): HTMLButtonElement {
  const found = [...document.querySelectorAll("button")].find(
    (element) => element.textContent?.trim() === text,
  );
  if (!found) throw new Error(`no button ${text}`);
  return found as HTMLButtonElement;
}

beforeEach(() => {
  container = document.createElement("div");
  document.body.appendChild(container);
  root = createRoot(container);
  apiMocks.getSessionMaintenance.mockReset();
  apiMocks.discardStuckTurn.mockReset();
  apiMocks.getSessionMaintenance.mockResolvedValue({ sessions: [STUCK] });
  apiMocks.discardStuckTurn.mockResolvedValue({ ok: true, admission: {} });
});

afterEach(async () => {
  await act(async () => root.unmount());
  container.remove();
  vi.clearAllMocks();
});

describe("MaintenancePanel", () => {
  it("lists queued and stuck turns per session", async () => {
    await act(async () => root.render(<MaintenancePanel />));
    await waitFor(() => document.body.textContent?.includes("the lost question") === true);
    const text = document.body.textContent ?? "";
    expect(text).toContain("Wedged chat");
    expect(text).toContain("2 queued");
    expect(text).toContain("1 stuck");
    expect(text).toContain("seq 7 · a3dfb44e");
  });

  it("does not clear a turn until the confirmation is accepted", async () => {
    await act(async () => root.render(<MaintenancePanel />));
    await waitFor(() => document.body.textContent?.includes("Clear stuck turn") === true);

    await act(async () => button("Clear stuck turn").click());
    expect(document.querySelector('[role="dialog"]')).not.toBeNull();
    const dialogText = document.querySelector('[role="dialog"]')?.textContent ?? "";
    expect(dialogText).toContain("NOT replayed");
    expect(dialogText).toContain("run in order");
    expect(apiMocks.discardStuckTurn).not.toHaveBeenCalled();

    await act(async () => button("Clear turn").click());
    expect(apiMocks.discardStuckTurn).toHaveBeenCalledWith(
      STUCK.session_id,
      STUCK.admissions[0].admission_id,
    );
    await waitFor(() => apiMocks.getSessionMaintenance.mock.calls.length >= 2);
  });

  it("keeps the turn when the confirmation is cancelled", async () => {
    await act(async () => root.render(<MaintenancePanel />));
    await waitFor(() => document.body.textContent?.includes("Clear stuck turn") === true);

    await act(async () => button("Clear stuck turn").click());
    await act(async () => button("Cancel").click());
    expect(document.querySelector('[role="dialog"]')).toBeNull();
    expect(apiMocks.discardStuckTurn).not.toHaveBeenCalled();
  });

  it("shows an empty state when nothing is waiting", async () => {
    apiMocks.getSessionMaintenance.mockResolvedValue({ sessions: [] });
    await act(async () => root.render(<MaintenancePanel />));
    await waitFor(() => document.body.textContent?.includes("No queued or stuck turns.") === true);
  });
});
