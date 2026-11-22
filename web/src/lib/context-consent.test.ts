import { describe, expect, it } from "vitest";
import { normalizeContextConsentOrigin, consentRequiredForConnection } from "./context-consent";

describe("context-consent", () => {
  it("normalizes origin for http/https", () => {
    expect(normalizeContextConsentOrigin("https://example.com/path")).toBe("https://example.com");
    expect(normalizeContextConsentOrigin("http://localhost:8080")).toBe("http://localhost:8080");
  });
  it("returns false for loopback", () => {
    expect(consentRequiredForConnection({ gatewayUrl: "http://localhost" })).toBe(false);
  });
});