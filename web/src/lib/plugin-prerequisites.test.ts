import { afterEach, describe, expect, it, vi } from "vitest";

import { api, type PluginPrerequisitePlan } from "@/lib/api";
import { runDashboardPluginToggle } from "@/lib/plugin-prerequisites";

const copy = {
  prerequisitesBody: (name: string, home: string) => `needs ${name} ${home}`,
  dependentsBody: (name: string, dependents: string, verb: string) => `${verb} ${name}: ${dependents}`,
};
const plan = (approval: string): PluginPrerequisitePlan => ({
  root: "alpha",
  profile_home: "~/.hermes",
  approval,
  steps: [{ id: "beta", action: "enable", key: "beta", source: "custom", adds: "", required_by: "alpha", pin: "" }],
  optional: [],
  problems: [],
});

afterEach(() => vi.restoreAllMocks());

describe("runDashboardPluginToggle", () => {
  it("shows the plan and retries the enable with its approval only after a yes", async () => {
    const enable = vi
      .spyOn(api, "enableAgentPlugin")
      .mockResolvedValueOnce({ ok: false, prerequisites_required: true, prerequisites: plan("enable:beta#1") })
      .mockResolvedValueOnce({ ok: true, prerequisites_enabled: ["beta"] });
    const ask = vi.fn().mockReturnValue(true);

    expect((await runDashboardPluginToggle("alpha", "enable", copy, ask))?.prerequisites_enabled).toEqual(["beta"]);
    expect(ask.mock.calls[0][0]).toContain("enable beta (required by alpha)");
    expect(enable).toHaveBeenLastCalledWith("alpha", "enable:beta#1");

    ask.mockReturnValue(false);
    enable.mockResolvedValueOnce({ ok: false, prerequisites_required: true, prerequisites: plan("enable:beta#1") });
    expect(await runDashboardPluginToggle("alpha", "enable", copy, ask)).toBeUndefined();
  });

  it("names the dependents before a removal and removes only once confirmed", async () => {
    const remove = vi.spyOn(api, "removeAgentPlugin").mockResolvedValueOnce({ ok: false, dependents: ["alpha"] });
    const ask = vi.fn().mockReturnValueOnce(false).mockReturnValueOnce(true);

    expect(await runDashboardPluginToggle("beta", "remove", copy, ask)).toBeUndefined();
    expect(ask.mock.calls[0][0]).toBe("remove beta: alpha");
    expect(remove).toHaveBeenCalledTimes(1);

    remove.mockResolvedValueOnce({ ok: false, dependents: ["alpha"] }).mockResolvedValueOnce({ ok: true });
    expect((await runDashboardPluginToggle("beta", "remove", copy, ask))?.ok).toBe(true);
    expect(remove).toHaveBeenLastCalledWith("beta", true);
  });
});
