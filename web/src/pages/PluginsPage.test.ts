import { describe, expect, it } from "vitest";
import type { MemoryProviderConfig, MemoryProviderInfo, MemoryProviderSetupInfo } from "@/lib/api";
import {
  isNotActiveYet,
  needsCredentials,
  setupHasDetails,
  setupHasInstallableSteps,
  withOpenedSetup,
} from "@/lib/memory-provider-setup";

describe("memory provider preparation", (): void => {
  it("offers preparation for a PM member without legacy pip declarations", (): void => {
    const setup: MemoryProviderSetupInfo = {
      pip_dependencies: [],
      python_dependencies_declared: true,
      external_dependencies: [],
      required_env: [],
      dependencies_installed: false,
    };
    expect(setupHasDetails(setup)).toBe(true);
    expect(setupHasInstallableSteps(setup)).toBe(true);
    expect(setupHasInstallableSteps({ ...setup, python_dependencies_declared: false })).toBe(false);
  });
});

describe("a memory provider the list did not load", (): void => {
  const setup: MemoryProviderSetupInfo = {
    pip_dependencies: [],
    external_dependencies: [{ name: "sidecar", install: "install sidecar", check: "sidecar --version" }],
    required_env: [],
    dependencies_installed: false,
  };
  const listed: MemoryProviderInfo = {
    name: "notes",
    description: "",
    available: false,
    configured: false,
    status: "needs_config",
    setup,
    not_loaded: true,
  };
  const opened = (required: boolean, dependencies_installed = true): MemoryProviderConfig => ({
    name: "notes",
    label: "Notes",
    setup: { ...setup, dependencies_installed },
    fields: [{
      key: "token", label: "Token", kind: "text", description: "", placeholder: "", required,
      value: "", is_set: false, options: [], url: "",
    }],
  });

  it("takes its dependency state from the opened settings, never from the list", (): void => {
    expect(withOpenedSetup(listed, null).setup).toBeUndefined();
    expect(withOpenedSetup(listed, opened(false)).setup?.dependencies_installed).toBe(true);
    const loaded = { ...listed, not_loaded: undefined };
    expect(withOpenedSetup(loaded, opened(false))).toBe(loaded);
  });

  it("asks for credentials only when a required one is missing", (): void => {
    expect(needsCredentials(listed, null)).toBe(false);
    expect(needsCredentials(listed, opened(false))).toBe(false);
    expect(needsCredentials(listed, opened(true, false))).toBe(false);
    expect(needsCredentials(listed, opened(true))).toBe(true);
    expect(needsCredentials({ ...listed, not_loaded: undefined }, null)).toBe(true);
  });

  it("does not call a turned-off provider merely inactive", (): void => {
    expect(isNotActiveYet(listed)).toBe(true);
    expect(isNotActiveYet({ ...listed, status: "unavailable" })).toBe(false);
  });
});
