// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { MemoryRouter } from "react-router";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { MemoryProviderConfig, MemoryProviderSetupInfo, MemoryProviderSetupResponse } from "@/lib/api-types";
import type { MemoryProviderInfo } from "@/lib/memory-provider-setup";
import PluginsPage from "./PluginsPage";

const api = vi.hoisted(() => ({
  getPluginsHub: vi.fn(),
  getPluginsCatalog: vi.fn(),
  getPluginAutoUpdate: vi.fn(),
  getMemoryProviderConfig: vi.fn(),
  setupMemoryProvider: vi.fn(),
}));
vi.mock("@/lib/api", () => ({ api }));
vi.mock("@/contexts/usePageHeader", () => ({ usePageHeader: () => ({ setAfterTitle: () => {} }) }));
(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const CREDENTIALS_HINT = "Add the required credentials";
const INSTALL = "Install provider dependencies";

function setup(name: string, dependencies_installed = false): MemoryProviderSetupInfo {
  return {
    pip_dependencies: [],
    external_dependencies: [{ name: `${name} helper`, install: `install-${name}`, check: `${name} --version` }],
    required_env: [],
    dependencies_installed,
  };
}

function listed(name: string): MemoryProviderInfo {
  return {
    name, description: "", available: false, configured: false, status: "needs_config", setup: setup(name), not_loaded: true,
  };
}

function settings(name: string, installed = false): MemoryProviderConfig {
  const field = { description: "", placeholder: "", required: true, url: "" };
  return {
    name,
    label: name,
    setup: setup(name, installed),
    fields: [{ ...field, key: "token", label: "Token", kind: "secret", value: "", is_set: false, options: [] }],
  };
}

function held<T>() {
  let release!: (value: T) => void;
  const promise = new Promise<T>((resolve) => { release = resolve; });
  return { promise, release: (value: T) => act(async () => { release(value); }) };
}

let root: Root;
const text = () => document.body.textContent ?? "";
const click = (el: Element) => act(async () => { (el as HTMLElement).click(); });
const selected = (id: string) => document.getElementById(id)!.closest('[role="combobox"]') ??
  document.querySelector(`#${id} [role="combobox"]`)!;

async function choose(id: string, option: string) {
  await click(selected(id));
  await click([...document.querySelectorAll('[role="option"]')].find((el) => el.textContent?.trim() === option)!);
}

async function openPage() {
  await act(async () => { root.render(<MemoryRouter><PluginsPage /></MemoryRouter>); });
}

beforeEach(() => {
  api.getPluginsHub.mockResolvedValue({
    plugins: [],
    orphan_dashboard_plugins: [],
    providers: {
      memory_provider: "", memory_options: [listed("alpha"), listed("notes")], context_engine: "compressor", context_options: [],
    },
  });
  api.getPluginsCatalog.mockResolvedValue({ entries: [], removed: [] });
  api.getPluginAutoUpdate.mockResolvedValue(null);
  root = createRoot(document.body.appendChild(document.createElement("div")));
});

afterEach(async () => {
  await act(async () => { root.unmount(); });
  document.body.replaceChildren();
  vi.resetAllMocks();
});

it("asks for a credential only while the form shows its field", async () => {
  const notes = settings("notes", true);
  const token = notes.fields[0];
  const options = ["local", "cloud"].map((value) => ({ value, label: value }));
  notes.fields = [
    { ...token, key: "mode", label: "Mode", kind: "select", value: "local", is_set: true, options },
    { ...token, when: { mode: "cloud" } },
  ];
  api.getMemoryProviderConfig.mockResolvedValue(notes);
  await openPage();
  await choose("mem-provider", "notes");
  expect(text()).not.toContain(CREDENTIALS_HINT);

  await choose("memory-mode", "cloud");
  expect(text()).toContain(CREDENTIALS_HINT);
});

it.each([true, false])("goes by the opened settings of a turned-off provider (dependencies present: %s)", async (present) => {
  const notes = held<MemoryProviderConfig>();
  const hub = await api.getPluginsHub();
  hub.providers.memory_options = [{ ...listed("notes"), status: "unavailable" }];
  api.getMemoryProviderConfig.mockReturnValue(notes.promise);
  await openPage();
  await choose("mem-provider", "notes");
  expect(text()).not.toContain(INSTALL);
  expect(text()).not.toContain("install-notes");

  await notes.release({ ...settings("notes", present), fields: [] });
  expect(text().includes(INSTALL)).toBe(!present);
  expect(text().includes("install-notes")).toBe(!present);
  expect(text()).not.toContain(CREDENTIALS_HINT);
});

describe("switching between memory providers", () => {
  it("shows setup steps only once the selected provider's own settings arrive", async () => {
    const notes = held<MemoryProviderConfig>();
    api.getMemoryProviderConfig.mockImplementation((name: string) =>
      name === "notes" ? notes.promise : Promise.resolve(settings(name)));
    await openPage();
    await choose("mem-provider", "alpha");
    expect(text()).toContain("install-alpha");

    await choose("mem-provider", "notes");
    expect(text()).not.toContain("install-alpha");
    expect(text()).not.toContain(INSTALL);

    await notes.release(settings("notes"));
    expect(text()).toContain("install-notes");
    expect(text()).toContain(INSTALL);
  });

  it("asks for credentials only once the selected provider's own settings arrive", async () => {
    const notes = held<MemoryProviderConfig>();
    api.getMemoryProviderConfig.mockImplementation((name: string) =>
      name === "notes" ? notes.promise : Promise.resolve(settings(name, true)));
    await openPage();
    await choose("mem-provider", "alpha");
    expect(text()).toContain(CREDENTIALS_HINT);

    await choose("mem-provider", "notes");
    expect(text()).not.toContain(CREDENTIALS_HINT);

    await notes.release(settings("notes", true));
    expect(text()).toContain(CREDENTIALS_HINT);
  });

  it.each([true, false])("applies a finished setup to its own provider only (switched away: %s)", async (switched) => {
    const run = held<MemoryProviderSetupResponse>();
    api.getMemoryProviderConfig.mockImplementation((name: string) => Promise.resolve(settings(name)));
    api.setupMemoryProvider.mockReturnValue(run.promise);
    await openPage();
    await choose("mem-provider", "alpha");
    await click([...document.querySelectorAll("button")].find((el) => el.textContent?.includes(INSTALL))!);
    if (switched) await choose("mem-provider", "notes");

    await run.release({
      ok: true,
      provider: "alpha",
      results: [{
        kind: "external_install", name: "alpha helper", status: "installed", command: "", returncode: 0, stdout: "", stderr: "",
      }],
      status: { ...listed("alpha"), setup: setup("alpha", true), not_loaded: undefined },
    });

    expect(selected("mem-provider").textContent).toContain(switched ? "notes" : "alpha");
    expect(text().includes("Setup results")).toBe(!switched);
    expect(text().includes("install-notes")).toBe(switched);
    expect(text()).not.toContain("install-alpha");
  });
});
