// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { resolveBrowserLocale } from "./browser-locale";
import { I18nProvider, LOCALE_META, useI18n } from "./context";
import type { Locale } from "./types";

const isLocale = (value: string): value is Locale => value in LOCALE_META;

function createMemoryStorage() {
  const store = new Map<string, string>();
  return {
    getItem: (key: string) => store.get(key) ?? null,
    setItem: (key: string, value: string) => {
      store.set(key, String(value));
    },
    removeItem: (key: string) => {
      store.delete(key);
    },
    clear: () => {
      store.clear();
    },
  };
}

function LocaleReadout() {
  const { locale } = useI18n();
  return <span data-testid="active-locale">{locale}</span>;
}

describe("resolveBrowserLocale", () => {
  it("maps standard regional tags to supported locales", () => {
    expect(resolveBrowserLocale(isLocale, ["uk-UA"])).toBe("uk");
    expect(resolveBrowserLocale(isLocale, ["uk_UA"])).toBe("uk");
    expect(resolveBrowserLocale(isLocale, ["ja-JP"])).toBe("ja");
    expect(resolveBrowserLocale(isLocale, ["es-MX"])).toBe("es");
    expect(resolveBrowserLocale(isLocale, ["de-AT"])).toBe("de");
    expect(resolveBrowserLocale(isLocale, ["pt-BR"])).toBe("pt");
  });

  it("maps all Traditional Chinese variants before base-language fallback", () => {
    for (const tag of ["zh-TW", "zh-HK", "zh-MO", "zh-Hant", "zh-Hant-TW", "zh-Hant-HK", "zh-Hant-MO", "zh_Hant_MO"]) {
      expect(resolveBrowserLocale(isLocale, [tag]), tag).toBe("zh-hant");
    }
  });

  it("maps Simplified Chinese variants to zh", () => {
    for (const tag of ["zh", "zh-CN", "zh-SG", "zh-Hans", "zh-Hans-CN"]) {
      expect(resolveBrowserLocale(isLocale, [tag]), tag).toBe("zh");
    }
  });

  it("falls through unsupported primary preferences to supported secondary ones", () => {
    expect(resolveBrowserLocale(isLocale, ["pl-PL", "uk-UA"])).toBe("uk");
    expect(resolveBrowserLocale(isLocale, ["", "sv-SE", "fr-CA"])).toBe("fr");
  });

  it("falls back to English when no candidate is supported", () => {
    expect(resolveBrowserLocale(isLocale, ["pl-PL", "sv-SE"])).toBe("en");
    expect(resolveBrowserLocale(isLocale, [])).toBe("en");
  });
});

describe("I18nProvider initial locale", () => {
  let container: HTMLDivElement;
  let root: Root;
  let storage: ReturnType<typeof createMemoryStorage>;
  let origLanguage: PropertyDescriptor | undefined;
  let origLanguages: PropertyDescriptor | undefined;

  beforeEach(() => {
    storage = createMemoryStorage();
    vi.stubGlobal("localStorage", storage);
    origLanguage = Object.getOwnPropertyDescriptor(window.navigator, "language");
    origLanguages = Object.getOwnPropertyDescriptor(window.navigator, "languages");
  });

  afterEach(async () => {
    await act(async () => root?.unmount());
    container?.remove();
    if (origLanguage) {
      Object.defineProperty(window.navigator, "language", origLanguage);
    } else {
      delete (window.navigator as { language?: string }).language;
    }
    if (origLanguages) {
      Object.defineProperty(window.navigator, "languages", origLanguages);
    } else {
      delete (window.navigator as { languages?: readonly string[] }).languages;
    }
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  function setNavigatorLanguages(languages: readonly string[], language = languages[0] ?? "") {
    Object.defineProperty(window.navigator, "languages", {
      configurable: true,
      value: languages,
    });
    Object.defineProperty(window.navigator, "language", {
      configurable: true,
      value: language,
    });
  }

  async function renderReadout() {
    container = document.createElement("div");
    document.body.append(container);
    root = createRoot(container);
    await act(async () => {
      root.render(
        <I18nProvider>
          <LocaleReadout />
        </I18nProvider>,
      );
    });
    return container.querySelector('[data-testid="active-locale"]')?.textContent;
  }

  it("prefers a valid stored locale over browser preferences", async () => {
    storage.setItem("hermes-locale", "ja");
    setNavigatorLanguages(["uk-UA", "en-US"]);
    expect(await renderReadout()).toBe("ja");
  });

  it("falls back to navigator.languages when stored locale is missing or invalid", async () => {
    storage.setItem("hermes-locale", "invalid-locale");
    setNavigatorLanguages(["pl-PL", "uk-UA"], "pl-PL");
    expect(await renderReadout()).toBe("uk");
  });

  it("uses navigator.language when navigator.languages is empty", async () => {
    setNavigatorLanguages([], "zh-Hant-MO");
    expect(await renderReadout()).toBe("zh-hant");
  });
});
