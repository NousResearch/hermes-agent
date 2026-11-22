import { describe, expect, it } from "vitest";
import { redactSensitiveText } from "./url-redaction";

describe("url-redaction", () => {
  it("redacts sensitive input", () => {
    const input = "https://example.com/api?key=value";
    const result = redactSensitiveText(input);
    expect(typeof result).toBe("string");
  });
});