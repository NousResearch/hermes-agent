import { applyDocumentLocale, LOCALE_ENDONYMS } from "@hermes/shared/i18n";
import { createContext, useContext, useState, useCallback, useEffect, useRef, type ReactNode } from "react";
import type { Locale, Translations } from "./types";
import { en } from "./en";
import { fetchLanguagePack, installLanguagePack } from "./packs";

// Only English is bundled; every other locale's catalog is the official language-pack plugin's
// `web/<lang>.json`, read on demand (see ./packs). Translations are maintained in that pack.
const SUPPORTED_LOCALES: readonly Locale[] = [
  "en", "zh", "zh-hant", "ja", "de", "es", "fr", "tr", "uk", "af", "ko", "it", "ga", "pt", "ru", "hu", "ar",
];

// Display metadata for the language picker — endonyms from @hermes/shared so the
// desktop and web pickers can never disagree on a language's native name.
export const LOCALE_META: Record<Locale, { name: string }> = Object.fromEntries(
  SUPPORTED_LOCALES.map((id) => [id, { name: LOCALE_ENDONYMS[id] }]),
) as Record<Locale, { name: string }>;

const STORAGE_KEY = "hermes-locale";

function isLocale(value: string): value is Locale {
  return (SUPPORTED_LOCALES as string[]).includes(value);
}

function getStoredLocale(): Locale {
  try {
    const stored = localStorage.getItem(STORAGE_KEY);
    if (stored && isLocale(stored)) return stored;
  } catch {
    // SSR or privacy mode
  }
  return "en";
}

function storeLocale(l: Locale): void {
  try {
    localStorage.setItem(STORAGE_KEY, l);
  } catch {
    // ignore
  }
}

interface I18nContextValue {
  locale: Locale;
  /** Explicit pick: installs the language's pack when needed, then switches. Rejects (keeping
   *  the current language) when the install or the catalog load fails. */
  setLocale: (l: Locale) => Promise<void>;
  t: Translations;
}

const I18nContext = createContext<I18nContextValue>({
  locale: "en",
  setLocale: async () => {},
  t: en,
});

export function I18nProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<{ locale: Locale; t: Translations }>({ locale: "en", t: en });
  const request = useRef(0);

  // A stored preference only READS an already-installed pack; when the pack is absent the
  // dashboard stays English and nothing is installed.
  useEffect(() => {
    const stored = getStoredLocale();
    if (stored === "en") return;
    const ticket = ++request.current;
    fetchLanguagePack(stored).then(
      (t) => {
        if (ticket === request.current) setState({ locale: stored, t });
      },
      (err: unknown) => console.warn(`Language pack '${stored}' is not available; showing English.`, err),
    );
  }, []);

  const setLocale = useCallback(async (l: Locale) => {
    const ticket = ++request.current;
    if (l === "en") {
      setState({ locale: "en", t: en });
      storeLocale("en");
      return;
    }
    await installLanguagePack(l);
    const t = await fetchLanguagePack(l);
    if (ticket !== request.current) return;
    setState({ locale: l, t });
    storeLocale(l);
  }, []);

  useEffect(() => {
    applyDocumentLocale(state.locale);
  }, [state.locale]);

  const value: I18nContextValue = {
    locale: state.locale,
    setLocale,
    t: state.t,
  };

  return (
    <I18nContext.Provider value={value}>
      {children}
    </I18nContext.Provider>
  );
}

export function useI18n() {
  return useContext(I18nContext);
}
