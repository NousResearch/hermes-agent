import { describe, expect, it } from "vitest";

import type { SessionInfo } from "@/lib/api";
import {
  bucketKeyFor,
  groupThreadsByRecency,
  isInWorkspace,
  partitionPinned,
  projectName,
  threadTimestamp,
  threadTitle,
  threadWorkspace,
} from "@/lib/session-threads";

function session(overrides: Partial<SessionInfo> = {}): SessionInfo {
  return {
    id: "s1",
    source: "tui",
    model: "m",
    title: "Titel",
    started_at: 0,
    ended_at: null,
    last_active: 0,
    is_active: false,
    message_count: 1,
    tool_call_count: 0,
    input_tokens: 0,
    output_tokens: 0,
    preview: null,
    ...overrides,
  };
}

/** Local noon on a fixed day — bucket math must not depend on the runner's TZ. */
function localNoon(year: number, month: number, day: number): number {
  return new Date(year, month - 1, day, 12, 0, 0, 0).getTime();
}

const NOW = localNoon(2026, 12, 15);

describe("bucketKeyFor", () => {
  it("puts today's chats in the today bucket regardless of the hour", () => {
    expect(bucketKeyFor(localNoon(2026, 12, 15) - 11 * 3_600_000, NOW)).toBe("today");
    expect(bucketKeyFor(localNoon(2026, 12, 15), NOW)).toBe("today");
  });

  it("uses calendar days, not 24h windows", () => {
    // 12 h earlier is still the previous calendar day.
    expect(bucketKeyFor(localNoon(2026, 12, 14) + 23 * 3_600_000 - 12 * 3_600_000, NOW)).toBe(
      "yesterday",
    );
    expect(bucketKeyFor(localNoon(2026, 12, 14), NOW)).toBe("yesterday");
  });

  it("buckets by age bands and tolerates future timestamps", () => {
    expect(bucketKeyFor(localNoon(2026, 12, 11), NOW)).toBe("previous7");
    expect(bucketKeyFor(localNoon(2026, 12, 1), NOW)).toBe("previous30");
    expect(bucketKeyFor(localNoon(2026, 9, 1), NOW)).toBe("older");
    expect(bucketKeyFor(localNoon(2026, 12, 16), NOW)).toBe("today");
  });
});

describe("groupThreadsByRecency", () => {
  it("drops empty buckets and keeps newest-first order inside a bucket", () => {
    const older = session({ id: "old", last_active: localNoon(2026, 9, 1) / 1000 });
    const todayEarly = session({ id: "t1", last_active: localNoon(2026, 12, 15) / 1000 - 3600 });
    const todayLate = session({ id: "t2", last_active: localNoon(2026, 12, 15) / 1000 });
    const groups = groupThreadsByRecency([older, todayEarly, todayLate], NOW);

    expect(groups.map((g) => g.key)).toEqual(["today", "older"]);
    expect(groups[0].sessions.map((s) => s.id)).toEqual(["t2", "t1"]);
  });

  it("returns no groups for an empty list", () => {
    expect(groupThreadsByRecency([], NOW)).toEqual([]);
  });
});

describe("partitionPinned", () => {
  it("splits pinned chats from the chronological rest", () => {
    const pinned = session({ id: "p", pinned: true });
    const plain = session({ id: "n" });
    const { pinned: p, rest } = partitionPinned([pinned, plain]);
    expect(p.map((s) => s.id)).toEqual(["p"]);
    expect(rest.map((s) => s.id)).toEqual(["n"]);
  });
});

describe("threadTitle", () => {
  it("prefers the title, then the preview, then the fallback", () => {
    expect(threadTitle(session({ title: "Einkauf" }), "Ohne Titel")).toBe("Einkauf");
    expect(threadTitle(session({ title: "Untitled", preview: "  hallo   welt " }), "x")).toBe(
      "hallo welt",
    );
    expect(threadTitle(session({ title: null, preview: null }), "Ohne Titel")).toBe("Ohne Titel");
  });

  it("truncates long previews", () => {
    const long = "a".repeat(200);
    const label = threadTitle(session({ title: null, preview: long }), "x");
    expect(label.length).toBe(90);
    expect(label.endsWith("…")).toBe(true);
  });
});

describe("threadTimestamp", () => {
  it("converts epoch seconds to milliseconds and prefers last activity", () => {
    expect(threadTimestamp(session({ last_active: 10, started_at: 5 }))).toBe(10_000);
    expect(threadTimestamp(session({ last_active: 0, started_at: 5 }))).toBe(5_000);
  });
});

describe("workspace helpers", () => {
  it("labels a project by its last path segment", () => {
    expect(projectName("/home/zencu/wildmut/", "Projekt")).toBe("wildmut");
    expect(projectName("C:\\dev\\codingheim", "Projekt")).toBe("codingheim");
    expect(projectName("", "Projekt")).toBe("Projekt");
  });

  it("prefers the git root and falls back to cwd", () => {
    expect(threadWorkspace(session({ cwd: "/a/b", git_repo_root: "/a/b/repo" }))).toBe("/a/b/repo");
    expect(threadWorkspace(session({ cwd: "/a/b", git_repo_root: null }))).toBe("/a/b");
    expect(threadWorkspace(session({ cwd: null, git_repo_root: null }))).toBe("");
  });

  it("matches chats inside a workspace, including nested paths", () => {
    const nested = session({ cwd: "/repo/pkg/sub", git_repo_root: null });
    expect(isInWorkspace(nested, "/repo")).toBe(true);
    expect(isInWorkspace(nested, "/repo/")).toBe(true);
    expect(isInWorkspace(nested, "/other")).toBe(false);
    expect(isInWorkspace(nested, "")).toBe(false);
    // Sibling prefix must not match.
    expect(isInWorkspace(session({ cwd: "/repo-other" }), "/repo")).toBe(false);
  });
});
