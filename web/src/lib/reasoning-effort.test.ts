import { describe, it, expect } from "vitest";
import {
  EFFORT_OPTIONS,
  VALID_EFFORTS,
  effortOptionsFor,
  normalizeEffort,
  persistentOfferedIn,
} from "./reasoning-effort";

describe("normalizeEffort", () => {
  it("treats empty/unset as the Hermes default (medium)", () => {
    expect(normalizeEffort("")).toBe("medium");
    expect(normalizeEffort(null)).toBe("medium");
    expect(normalizeEffort(undefined)).toBe("medium");
    expect(normalizeEffort("   ")).toBe("medium");
  });

  it("passes through every valid effort level", () => {
    for (const level of VALID_EFFORTS) {
      expect(normalizeEffort(level)).toBe(level);
    }
  });

  it("is case- and whitespace-insensitive", () => {
    expect(normalizeEffort("HIGH")).toBe("high");
    expect(normalizeEffort("  XHigh  ")).toBe("xhigh");
  });

  it("falls back to medium for unknown values", () => {
    expect(normalizeEffort("turbo")).toBe("medium");
    expect(normalizeEffort(42)).toBe("medium");
  });
});

describe("EFFORT_OPTIONS", () => {
  it("every option value is in VALID_EFFORTS (no orphan labels)", () => {
    for (const opt of EFFORT_OPTIONS) {
      expect(VALID_EFFORTS.has(opt.value)).toBe(true);
    }
  });
});

describe("GPT-6.3 Astra Persistent gating", () => {
  const options = {
    providers: [
      {
        name: "OpenAI",
        slug: "openai-api",
        models: ["gpt-6.3-astra", "gpt-6.2-sol"],
        capabilities: {
          "gpt-6.3-astra": { fast: false, reasoning: true, persistent_reasoning: true },
          "gpt-6.2-sol": { fast: false, reasoning: true },
        },
      },
    ],
  } as unknown as Parameters<typeof persistentOfferedIn>[0];

  it("offers Persistent only when the backend marks the route", () => {
    expect(effortOptionsFor(false).map((o) => o.value)).not.toContain("persistent");
    expect(effortOptionsFor(true).map((o) => o.value)).toContain("persistent");
    // A saved value stays selectable after a model change.
    expect(effortOptionsFor(false, "persistent").map((o) => o.value)).toContain("persistent");
  });

  it("reads capabilities.persistent_reasoning, including a -900k pick of the base", () => {
    expect(persistentOfferedIn(options, "openai-api", "gpt-6.3-astra")).toBe(true);
    expect(persistentOfferedIn(options, "openai-api", "gpt-6.3-astra-900k")).toBe(true);
    expect(persistentOfferedIn(options, "openai-api", "gpt-6.2-sol")).toBe(false);
    expect(persistentOfferedIn(options, "openrouter", "gpt-6.3-astra")).toBe(false);
    expect(persistentOfferedIn(null, "openai-api", "gpt-6.3-astra")).toBe(false);
  });
});
