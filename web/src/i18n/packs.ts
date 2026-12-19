import { isRecord } from "@hermes/shared/i18n";

import { fetchJSON } from "@/lib/api";

import { en } from "./en";
import type { Locale, Translations } from "./types";

// Non-English dashboard catalogs live in the official language-pack plugin as data-only JSON
// (`web/<lang>.json`); the bundle ships English alone. Reading a catalog never installs: only an
// explicit pick calls `installLanguagePack` first.

/** Overlay a pack's JSON on English, taking only leaves whose kind matches English (strings, and
 *  string arrays of the same length). Functions, unknown keys and mismatched shapes keep English. */
function overlay(base: unknown, pack: unknown): unknown {
  if (typeof base === "string") return typeof pack === "string" ? pack : base;
  if (Array.isArray(base)) {
    const ok = Array.isArray(pack) && pack.length === base.length && pack.every((v) => typeof v === "string");
    return ok ? pack : base;
  }
  if (!isRecord(base) || !isRecord(pack)) return base;
  const out: Record<string, unknown> = { ...base };
  for (const key of Object.keys(base)) {
    if (key in pack) out[key] = overlay(base[key], pack[key]);
  }
  return out;
}

export function translationsFromPack(pack: unknown): Translations {
  return overlay(en, pack) as Translations;
}

/** The installed pack's catalog for *lang*; rejects (404) when this profile has no pack. */
export async function fetchLanguagePack(lang: Exclude<Locale, "en">): Promise<Translations> {
  return translationsFromPack(await fetchJSON<unknown>(`/api/i18n/web/${encodeURIComponent(lang)}`));
}

/** Explicit, trusted install of the official pack for *lang* (the user picked it). */
export async function installLanguagePack(lang: Exclude<Locale, "en">): Promise<void> {
  await fetchJSON<{ lang: string }>("/api/i18n/install", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ lang }),
  });
}
