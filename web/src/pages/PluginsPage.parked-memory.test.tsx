// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { MemoryRouter } from "react-router";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { MemoryProviderSetupInfo } from "@/lib/memory-provider-setup";

const apiMocks = vi.hoisted(() => ({
  getPluginsHub: vi.fn(),
  getPluginAutoUpdate: vi.fn(async () => null),
  getPluginsCatalog: vi.fn(async () => ({ entries: [], removed: [] })),
  getMemoryProviderConfig: vi.fn(async () => ({ name: "ownprov", label: "ownprov", fields: [] })),
}));

vi.mock("@/lib/api", () => ({ api: apiMocks }));
vi.mock("@/contexts/usePageHeader", () => ({ usePageHeader: () => ({ setAfterTitle: vi.fn() }) }));
vi.mock("@/plugins", () => ({ PluginSlot: () => null }));

import { I18nProvider } from "@/i18n";
import PluginsPage from "./PluginsPage";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const NOTICE = "Memory provider 'ownprov' is turned off: plugins.disabled lists it.";
const INSTALL = "Install provider dependencies";
const COMPLETED = "Provider dependency setup completed.";

const installable: MemoryProviderSetupInfo = {
  pip_dependencies: [],
  external_dependencies: [{ name: "sidecar", install: "install-sidecar", check: "" }],
  required_env: [],
  dependencies_installed: false,
};
const envOnly: MemoryProviderSetupInfo = {
  ...installable,
  external_dependencies: [],
  required_env: ["OWNPROV_API_KEY"],
};

let container: HTMLDivElement;
let root: Root;

beforeEach(() => {
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
});

afterEach(async () => {
  await act(async () => root.unmount());
  container.remove();
});

async function pageText(setup: MemoryProviderSetupInfo): Promise<string> {
  apiMocks.getPluginsHub.mockResolvedValue({
    plugins: [],
    orphan_dashboard_plugins: [],
    providers: {
      memory_provider: "ownprov",
      memory_options: [
        {
          name: "ownprov",
          description: "",
          available: false,
          configured: false,
          status: "unavailable",
          setup,
          not_loaded: Boolean(setup.parked_notice),
        },
      ],
      context_engine: "",
      context_options: [],
    },
  });
  await act(async () => {
    root.render(
      <MemoryRouter>
        <I18nProvider>
          <PluginsPage />
        </I18nProvider>
      </MemoryRouter>,
    );
  });
  return container.textContent ?? "";
}

it.each([
  ["installable steps", installable, INSTALL],
  ["only required environment values", envOnly, COMPLETED],
])("says a turned-off memory provider is off instead of its setup hint: %s", async (_name, setup, hint) => {
  const off = await pageText({ ...setup, parked_notice: NOTICE });
  expect(off).toContain(NOTICE);
  expect(off).not.toContain(hint);
  expect(off).not.toContain("install-sidecar");
});

it("still offers the install steps of an enabled provider", async () => {
  const on = await pageText({ ...installable, parked_notice: null });
  expect(on).toContain(INSTALL);
  expect(on).toContain("install-sidecar");
});
