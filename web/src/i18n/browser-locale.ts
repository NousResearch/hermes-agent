import type { Locale } from "./types";

/**
 * Resolve the initial locale from an ordered list of browser language tags
 * (`navigator.languages` / `navigator.language`).
 *
 * Handles Traditional vs Simplified Chinese script and region subtags BEFORE
 * falling back to the base language tag so `zh-TW`, `zh-HK`, `zh-MO`,
 * `zh-Hant-TW`, and `zh-Hant-MO` resolve to `"zh-hant"` rather than `"zh"`.
 */
export function resolveBrowserLocale(
  isSupported: (value: string) => value is Locale,
  languages?: readonly string[],
): Locale {
  const candidates =
    languages ??
    (typeof navigator === "undefined"
      ? []
      : [
          ...(Array.isArray(navigator.languages) ? navigator.languages : []),
          ...(navigator.language ? [navigator.language] : []),
        ]);

  for (const raw of candidates) {
    if (!raw) continue;
    const normalized = raw.trim().toLowerCase().replace(/_/g, "-");
    if (!normalized) continue;
    const parts = normalized.split("-");
    const base = parts[0];

    if (base === "zh") {
      if (
        parts.includes("hant") ||
        parts.includes("tw") ||
        parts.includes("hk") ||
        parts.includes("mo")
      ) {
        return "zh-hant";
      }
      return "zh";
    }

    if (isSupported(normalized)) return normalized;
    if (base && isSupported(base)) return base;
  }

  return "en";
}
