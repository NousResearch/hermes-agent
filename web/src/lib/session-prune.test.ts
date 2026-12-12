import { describe, expect, it } from "vitest";

import { formatSessionPruneResult } from "./session-prune";

describe("formatSessionPruneResult", () => {
  it("reports a complete prune as the normal success message", () => {
    expect(formatSessionPruneResult({ removed: 201, skipped_open: 0 })).toBe(
      "Pruned 201 sessions",
    );
  });

  it("reports committed deletions and asks for a retry when incomplete", () => {
    expect(formatSessionPruneResult({ removed: 200, skipped_open: 0, incomplete: true })).toBe(
      "Pruned 200 sessions, but pruning did not finish. Retry to remove the remaining sessions.",
    );
  });
});
