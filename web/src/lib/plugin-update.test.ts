import { afterEach, describe, expect, it, vi } from "vitest";

import { api } from "@/lib/api";
import { runDashboardPluginUpdate } from "@/lib/plugin-update";

const copy = {
  consentBody: (name: string, sha: string) => `consent ${name} ${sha}`,
  scanBody: (name: string, count: number) => `scan ${name} ${count}`,
  scanBlocked: (name: string) => `blocked ${name}`,
};
const caution = {
  ok: false,
  scan_blocked: true,
  scan_verdict: "caution",
  scan_findings: [{ severity: "high", category: "execution", file: "helper.py", line: 1, description: "eval" }],
};

afterEach(() => vi.restoreAllMocks());

describe("runDashboardPluginUpdate", () => {
  it("shows a caution finding and retries with force only after the user agrees", async () => {
    const update = vi.spyOn(api, "updateAgentPlugin").mockResolvedValueOnce(caution).mockResolvedValueOnce({ ok: true });
    const ask = vi.fn().mockReturnValue(true);

    expect(await runDashboardPluginUpdate("tern", copy, ask)).toBe(true);
    expect(ask.mock.calls[0][0]).toContain("HIGH  helper.py:1  eval");
    expect(update).toHaveBeenLastCalledWith("tern", { acceptCapabilities: false, force: true });
  });

  it("asks before a pin that widens the plugin, and applies nothing when the answer is no", async () => {
    const update = vi.spyOn(api, "updateAgentPlugin").mockResolvedValueOnce({
      ok: false,
      consent_required: true,
      sha: "abcdef1234567890",
      delta_lines: ["hooks: pre_api_request, pre_verify"],
    });
    const ask = vi.fn().mockReturnValue(false);

    expect(await runDashboardPluginUpdate("tern", copy, ask)).toBe(false);
    // One question, whose text carries the surfaces the pin adds; no retry, so nothing was applied.
    expect(ask).toHaveBeenCalledTimes(1);
    expect(ask.mock.calls[0][0]).toContain("consent tern abcdef12");
    expect(ask.mock.calls[0][0]).toContain("hooks: pre_api_request, pre_verify");
    expect(update).toHaveBeenCalledTimes(1);
  });

  it("applies once the widened surfaces are confirmed", async () => {
    const update = vi
      .spyOn(api, "updateAgentPlugin")
      .mockResolvedValueOnce({ ok: false, consent_required: true, sha: "abcdef1234567890", delta_lines: ["tools: run"] })
      .mockResolvedValueOnce({ ok: true });

    expect(await runDashboardPluginUpdate("tern", copy, () => true)).toBe(true);
    expect(update).toHaveBeenLastCalledWith("tern", { acceptCapabilities: true, force: false });
  });

  it("cancel applies nothing, and a dangerous verdict throws without asking", async () => {
    const update = vi.spyOn(api, "updateAgentPlugin").mockResolvedValue(caution);
    expect(await runDashboardPluginUpdate("tern", copy, () => false)).toBe(false);
    expect(update).toHaveBeenCalledTimes(1);

    update.mockResolvedValue({ ...caution, scan_verdict: "dangerous" });
    const ask = vi.fn();
    await expect(runDashboardPluginUpdate("tern", copy, ask)).rejects.toThrow("blocked tern");
    expect(ask).not.toHaveBeenCalled();
  });
});
