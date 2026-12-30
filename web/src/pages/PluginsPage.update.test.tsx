// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { MemoryRouter } from "react-router";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import type { AgentPluginUpdateResponse, HubAgentPluginRow, PluginsHubResponse } from "@/lib/api";
import PluginsPage from "./PluginsPage";

const update = vi.hoisted(() => vi.fn<() => Promise<AgentPluginUpdateResponse>>());
const getPluginsHub = vi.hoisted(() => vi.fn<() => Promise<PluginsHubResponse>>());
vi.mock("@/lib/api", () => ({
  api: {
    getPluginsHub,
    getPluginsCatalog: async () => null,
    getPluginAutoUpdate: async () => ({ auto_apply: true, check_hours: 24 }),
    updateAgentPlugin: update,
  },
}));
vi.mock("@/contexts/usePageHeader", () => ({ usePageHeader: () => ({ setAfterTitle: () => undefined }) }));
vi.mock("@/plugins", () => ({ PluginSlot: () => null }));

const WARNING = "Run `hermes plugins enable demo` in a terminal to install them.";
const row: HubAgentPluginRow = {
  name: "demo", version: "1", description: "", source: "git", runtime_status: "enabled",
  has_dashboard_manifest: false, dashboard_manifest: null, path: "", can_remove: false, can_update_git: true,
  auth_required: false, auth_command: "", user_hidden: false,
};

let root: Root;
let container: HTMLDivElement;
(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

beforeEach(async () => {
  getPluginsHub.mockResolvedValue({
    plugins: [row], orphan_dashboard_plugins: [],
    providers: { memory_provider: "", memory_options: [], context_engine: "compressor", context_options: [] },
  });
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
  await act(async () => { root.render(<MemoryRouter><PluginsPage /></MemoryRouter>); });
});

afterEach(async () => {
  await act(async () => { root.unmount(); });
  container.remove();
});

it("shows what an applied update warns about", async () => {
  update.mockResolvedValue({ ok: true, warnings: [WARNING] });
  const button = [...container.querySelectorAll("button")].find((b) => b.textContent?.trim() === "Git pull");

  await act(async () => { button?.click(); });

  expect(update).toHaveBeenCalledTimes(1);
  expect(document.body.textContent).toContain(WARNING);
});
