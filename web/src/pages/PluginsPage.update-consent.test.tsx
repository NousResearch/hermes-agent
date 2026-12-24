// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const getPluginsHub = vi.hoisted(() => vi.fn());
const getPluginsCatalog = vi.hoisted(() => vi.fn());
const updateAgentPlugin = vi.hoisted(() => vi.fn());
const removeAgentPlugin = vi.hoisted(() => vi.fn());

vi.mock("@/lib/api", () => ({
  api: { getPluginsHub, getPluginsCatalog, updateAgentPlugin, removeAgentPlugin },
}));
vi.mock("@/contexts/usePageHeader", () => ({
  usePageHeader: () => ({ setAfterTitle: vi.fn(), setEnd: vi.fn(), setTitle: vi.fn() }),
}));
vi.mock("@/plugins", () => ({ PluginSlot: () => null }));
vi.mock("@/pages/PluginsPage_updateAll", () => ({ InstalledPluginsHeader: () => null }));
vi.mock("@/lib/memory-provider-setup", () => ({
  setupHasDetails: () => false,
  setupHasInstallableSteps: () => false,
}));

import { en } from "@/i18n/en";
import type { HubAgentPluginRow } from "@/lib/api";
import PluginsPage from "./PluginsPage";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const row: HubAgentPluginRow = {
  name: "plan-mode",
  version: "0.4.4",
  description: "",
  source: "catalog",
  runtime_status: "enabled",
  has_dashboard_manifest: false,
  dashboard_manifest: null,
  path: "/home/tahleen/.hermes/plugins/plan-mode",
  can_remove: false,
  can_update_git: true,
  auth_required: false,
  auth_command: "",
  user_hidden: false,
};

const consentRequired = {
  ok: false,
  consent_required: true,
  sha: "abcdef1234567890",
  delta_lines: ["hooks: pre_api_request, pre_verify"],
};

let container: HTMLDivElement;
let root: Root;

beforeEach(() => {
  updateAgentPlugin.mockReset();
  removeAgentPlugin.mockReset();
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
});

afterEach(async () => {
  await act(async () => root.unmount());
  container.remove();
});

async function renderPage() {
  getPluginsHub.mockResolvedValue({
    plugins: [row],
    orphan_dashboard_plugins: [],
    providers: {
      memory_provider: "",
      memory_options: [],
      context_engine: "compressor",
      context_options: [],
    },
  });
  getPluginsCatalog.mockResolvedValue({ entries: [], removed: [], generated_at: "" });
  await act(async () => { root.render(<PluginsPage />); });
}

function button(label: string): HTMLButtonElement | undefined {
  return [...document.querySelectorAll("button")].find((b) => b.textContent?.trim() === label);
}

async function click(label: string) {
  const el = button(label);
  if (!el) throw new Error(`Missing button ${label}`);
  await act(async () => { el.click(); });
}

describe("PluginsPage — plugin update consent", () => {
  it("asks in the page, shows what the new pin adds, and never leaves a declined click silent", async () => {
    updateAgentPlugin.mockResolvedValueOnce(consentRequired);
    await renderPage();

    await click(en.pluginsPage.updateGit);

    // The question is rendered by the page itself — not by a native dialog the browser may suppress.
    const dialog = document.querySelector('[role="alertdialog"]');
    expect(dialog).not.toBeNull();
    expect(dialog!.textContent).toContain("hooks: pre_api_request, pre_verify");
    expect(dialog!.textContent).toContain("abcdef12");

    await click(en.common.cancel);

    // Refused: nothing was applied, and the click still said why.
    expect(updateAgentPlugin).toHaveBeenCalledTimes(1);
    const toast = document.querySelector('[role="status"]');
    expect(toast).not.toBeNull();
    expect(toast!.textContent).toContain(en.pluginsPage.updateNotApplied);
    expect(toast!.textContent).toContain("hooks: pre_api_request, pre_verify");
  });

  it("applies on confirmation and reports success", async () => {
    updateAgentPlugin.mockResolvedValueOnce(consentRequired).mockResolvedValueOnce({ ok: true });
    await renderPage();

    await click(en.pluginsPage.updateGit);
    await click(en.common.confirm);

    expect(updateAgentPlugin).toHaveBeenLastCalledWith(row.name, {
      acceptCapabilities: true,
      force: false,
    });
    const toast = document.querySelector('[role="status"]');
    expect(toast).not.toBeNull();
    expect(toast!.textContent).toContain(en.pluginsPage.updateGit);
  });
});
