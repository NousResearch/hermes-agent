import { describe, expect, it } from "vitest";

import { resolveSlashCompletion } from "./slash-completion";

describe("resolveSlashCompletion", () => {
  it("strips the extra item's leading slash to avoid a doubled slash", () => {
    expect(
      resolveSlashCompletion("/det", { display: "/details", text: "/details" }, 1),
    ).toBe("/details");
  });

  it("keeps a bare command item's text as-is", () => {
    expect(resolveSlashCompletion("/hel", { display: "help", text: "help" }, 1)).toBe(
      "/help",
    );
  });

  it("falls back to plain concatenation when the input has no leading slash", () => {
    expect(
      resolveSlashCompletion("hel", { display: "help", text: "help" }, 0),
    ).toBe("help");
  });

  it("falls back to plain concatenation when replaceFrom is 0", () => {
    expect(
      resolveSlashCompletion("/det", { display: "/details", text: "/details" }, 0),
    ).toBe("/details");
  });

  it("preserves text after the replaced prefix", () => {
    expect(
      resolveSlashCompletion("/det extra", { display: "/details", text: "/details" }, 1),
    ).toBe("/details");
  });
});
