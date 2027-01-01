// @vitest-environment jsdom
// Job cards name the script a job runs, once: as the title when nothing else can be, otherwise on its own row.

import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";

import { I18nProvider } from "@/i18n";
import { PageHeaderContext } from "@/contexts/page-header-context";
import { api, type CronJob } from "@/lib/api";
import CronPage from "./CronPage";

const SCRIPT =
  "/home/user/.hermes/scripts/watchdogs/check-the-nightly-backup-finished.sh";

let container: HTMLDivElement;
let root: Root;

async function renderJob(job: Partial<CronJob>) {
  vi.spyOn(api, "getCronJobs").mockResolvedValue([
    { id: "job-1", enabled: true, ...job } as CronJob,
  ]);
  await act(async () =>
    root.render(
      <I18nProvider>
        <PageHeaderContext.Provider
          value={{ setAfterTitle: () => {}, setEnd: () => {}, setTitle: () => {} }}
        >
          <CronPage />
        </PageHeaderContext.Provider>
      </I18nProvider>,
    ),
  );
}

const scriptRow = () =>
  Array.from(container.querySelectorAll("p")).find((el) =>
    el.textContent?.startsWith("script: "),
  );
const withTooltip = () => container.querySelectorAll(`[title="${SCRIPT}"]`);

beforeEach(() => {
  vi.stubGlobal(
    "ResizeObserver",
    class {
      observe() {}
      unobserve() {}
      disconnect() {}
    },
  );
  vi.spyOn(api, "getProfiles").mockRejectedValue(new Error("offline"));
  vi.spyOn(api, "getCronDeliveryTargets").mockRejectedValue(new Error("offline"));
  vi.spyOn(api, "getSkills").mockRejectedValue(new Error("offline"));
  vi.spyOn(api, "getToolsets").mockRejectedValue(new Error("offline"));
  vi.spyOn(api, "getModelOptions").mockRejectedValue(new Error("offline"));
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
});

afterEach(async () => {
  await act(async () => root.unmount());
  container.remove();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("CronPage script path", () => {
  it("shows the script of a named job on its own row", async () => {
    await renderJob({ name: "Backup check", script: SCRIPT, no_agent: true });
    expect(container.textContent).toContain("Backup check");
    expect(scriptRow()?.textContent).toBe(`script: ${SCRIPT}`);
    expect(scriptRow()?.title).toBe(SCRIPT);
  });

  it("shows an unnamed script job's path once, as the title, with the full path as tooltip", async () => {
    await renderJob({ script: SCRIPT, no_agent: true });
    expect(scriptRow()).toBeUndefined();
    expect(withTooltip()).toHaveLength(1);
    expect(withTooltip()[0].textContent).toBe(`${SCRIPT.slice(0, 60)}...`);
  });

  it("adds nothing to a job that only has a prompt", async () => {
    await renderJob({ prompt: "Summarize my inbox" });
    expect(container.textContent).toContain("Summarize my inbox");
    expect(container.textContent).not.toContain("script:");
  });
});
