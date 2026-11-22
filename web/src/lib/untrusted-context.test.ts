import { describe, expect, it } from "vitest";
import { sanitizeHtml, renderMarkdownSafe } from "./untrusted-context";

describe("untrusted-context", () => {
  it("sanitizes HTML", () => {
    const input = "<p>Safe content</p>";
    const result = sanitizeHtml(input);
    expect(result).toBe("<p>Safe content</p>");
  });
  it("renders markdown safely", () => {
    const result = renderMarkdownSafe("**Bold**");
    expect(result).toContain("<strong>Bold</strong>");
  });
});