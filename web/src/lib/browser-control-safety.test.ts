import { describe, expect, it } from "vitest";
import { BROWSER_CONTROL_RISKS, validateBrowserControlUrl, isRestrictedUrl } from "./browser-control-safety";

describe("browser-control-safety", () => {
  it("has risk constants", () => {
    expect(BROWSER_CONTROL_RISKS.SAFE).toBe("safe");
    expect(BROWSER_CONTROL_RISKS.APPROVAL).toBe("approval-required");
    expect(BROWSER_CONTROL_RISKS.BLOCKED).toBe("blocked");
  });
  it("validates URLs", () => {
    expect(validateBrowserControlUrl("https://example.com").ok).toBe(true);
    expect(isRestrictedUrl("https://example.com")).toBe(false);
  });
});