import { describe, it, expect } from "vitest";
import { shouldRefreshSessions } from "./session-refresh";

describe("shouldRefreshSessions", () => {
  it("returns false on the first poll (no baseline yet)", () => {
    expect(shouldRefreshSessions(undefined, "s2")).toBe(false);
    expect(shouldRefreshSessions(undefined, null)).toBe(false);
  });

  it("treats a list known to be empty as a baseline", () => {
    expect(shouldRefreshSessions(null, null)).toBe(false);
    expect(shouldRefreshSessions(null, "s1")).toBe(true);
    expect(shouldRefreshSessions("s1", null)).toBe(true);
  });

  it("returns false when the newest session id is unchanged", () => {
    expect(shouldRefreshSessions("s1", "s1")).toBe(false);
  });

  it("returns true when a new session appears at the head of the list", () => {
    expect(shouldRefreshSessions("s1", "s2")).toBe(true);
  });
});
