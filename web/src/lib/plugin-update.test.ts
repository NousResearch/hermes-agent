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

const review = (revision: string) => ({
  ok: false,
  consent_required: true,
  sha: revision,
  delta_lines: ["Python packages it installs: httpx-sse"],
  update_review: { revision, delta: {}, delta_lines: [], python_dependencies: ["httpx-sse"], activation_required: false },
});

describe("runDashboardPluginUpdate", () => {
  it("approves the review by its full commit and asks again when the source moved", async () => {
    const [first, second] = ["a".repeat(40), "b".repeat(40)];
    const update = vi
      .spyOn(api, "updateAgentPlugin")
      .mockResolvedValueOnce(review(first))
      .mockResolvedValueOnce(review(second))
      .mockResolvedValueOnce({ ok: true });
    const ask = vi.fn().mockReturnValue(true);

    expect(await runDashboardPluginUpdate("tern", copy, ask)).toBe(true);
    expect(ask.mock.calls.map(([text]) => text)).toEqual([
      `consent tern ${"a".repeat(8)}\nPython packages it installs: httpx-sse`,
      `consent tern ${"b".repeat(8)}\nPython packages it installs: httpx-sse`,
    ]);
    expect(update.mock.calls.map(([, options]) => options?.approval?.revision)).toEqual([undefined, first, second]);
    expect(update.mock.calls[2][1]?.approval).toEqual({
      revision: second,
      delta: {},
      python_dependencies: ["httpx-sse"],
      activation_required: false,
    });
  });

  it("never reports an update as applied when an older backend asks for consent again", async () => {
    vi.spyOn(api, "updateAgentPlugin").mockResolvedValue({ ok: false, consent_required: true, error: "not applied" });
    await expect(runDashboardPluginUpdate("tern", copy, () => true)).rejects.toThrow("not applied");
  });

  it("shows a caution finding and retries with force only after the user agrees", async () => {
    const update = vi.spyOn(api, "updateAgentPlugin").mockResolvedValueOnce(caution).mockResolvedValueOnce({ ok: true });
    const ask = vi.fn().mockReturnValue(true);

    expect(await runDashboardPluginUpdate("tern", copy, ask)).toBe(true);
    expect(ask.mock.calls[0][0]).toContain("HIGH  helper.py:1  eval");
    expect(update).toHaveBeenLastCalledWith("tern", { acceptCapabilities: false, force: true });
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
