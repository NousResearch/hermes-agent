import { LOCALE_ENDONYMS } from "@hermes/shared/i18n";
import { describe, expect, it } from "vitest";
import { en } from "./en";
import { sv } from "./sv";

function leaves(value: unknown, path = ""): Map<string, string> {
  const result = new Map<string, string>();
  if (typeof value === "string") result.set(path, value);
  else if (value && typeof value === "object") {
    for (const [key, child] of Object.entries(value)) {
      for (const [name, text] of leaves(child, path ? `${path}.${key}` : key)) result.set(name, text);
    }
  }
  return result;
}

describe("Swedish locale", () => {
  it("uses the Swedish endonym and translated interface text", () => {
    expect(LOCALE_ENDONYMS.sv).toBe("Svenska");
    expect(sv.common.save).toBe("Spara");
    expect(sv.sessionsUi?.renameSession).not.toBeUndefined();
  });

  it("provides every English key after locale fallback", () => {
    expect([...leaves(sv).keys()].sort()).toEqual([...leaves(en).keys()].sort());
  });

  it("preserves interpolation parameters in translated strings", () => {
    const english = leaves(en);
    // English uses {s} as an optional plural suffix, which Swedish need not retain.
    const placeholders = (s: string) => [...s.matchAll(/\{([A-Za-z]\w*)\}/g)].map((m) => m[1]).filter((key) => key !== "s").sort();
    const mismatches: string[] = [];
    for (const [key, text] of leaves(sv)) {
      const source = english.get(key);
      if (source !== undefined && JSON.stringify(placeholders(source)) !== JSON.stringify(placeholders(text))) {
        mismatches.push(key);
      }
    }
    expect(mismatches).toEqual([]);
  });
});
