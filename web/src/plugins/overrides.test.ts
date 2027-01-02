import { afterEach, describe, expect, it, vi } from "vitest";

import { partitionPluginRoutes } from "./overrides";
import type { PluginManifest } from "./types";

function manifest(
  name: string,
  tab: PluginManifest["tab"],
): PluginManifest {
  return {
    name,
    label: name,
    description: `${name} plugin`,
    icon: "Puzzle",
    version: "1.0.0",
    tab,
    entry: "index.js",
    has_api: false,
    source: "local",
  };
}

function warnSpy() {
  return vi.spyOn(console, "warn").mockImplementation(() => {});
}

describe("partitionPluginRoutes", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("keeps the first plugin when two claim the same override", () => {
    const warn = warnSpy();
    const first = manifest("first", { path: "/first", override: "/sessions" });
    const second = manifest("second", { path: "/second", override: "/sessions" });

    const { byOverride, addons } = partitionPluginRoutes([first, second], true);

    expect(byOverride.get("/sessions")).toBe(first);
    expect(byOverride.size).toBe(1);
    expect(addons).toEqual([]);

    expect(warn).toHaveBeenCalledTimes(1);
    const message = warn.mock.calls[0]?.[0];
    expect(message).toContain("first");
    expect(message).toContain("second");
    expect(message).toContain("/sessions");
  });

  it("warns only in development", () => {
    const devWarn = warnSpy();
    partitionPluginRoutes(
      [
        manifest("first", { path: "/first", override: "/sessions" }),
        manifest("second", { path: "/second", override: "/sessions" }),
      ],
      false,
    );
    expect(devWarn).not.toHaveBeenCalled();
    vi.restoreAllMocks();

    const defaultWarn = warnSpy();
    partitionPluginRoutes([
      manifest("first", { path: "/first", override: "/sessions" }),
      manifest("second", { path: "/second", override: "/sessions" }),
    ]);
    expect(defaultWarn).toHaveBeenCalledTimes(1);
  });

  it("keeps distinct overrides and add-on tabs unchanged", () => {
    const warn = warnSpy();
    const sessions = manifest("sessions", { path: "/sessions", override: "/sessions" });
    const home = manifest("home", { path: "/home", override: "/" });
    const addon = manifest("addon", { path: "/addon" });

    const { byOverride, addons } = partitionPluginRoutes([sessions, home, addon], true);

    expect(byOverride.get("/sessions")).toBe(sessions);
    expect(byOverride.get("/")).toBe(home);
    expect(byOverride.size).toBe(2);
    expect(addons).toEqual([addon]);
    expect(warn).not.toHaveBeenCalled();
  });
});
