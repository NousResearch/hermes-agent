// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { I18nProvider, useI18n } from "@/i18n/context";
import { LanguageSwitcher } from "./LanguageSwitcher";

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

function ActiveLocaleProbe() {
  const { locale } = useI18n();
  return <span data-testid="active-locale">{locale}</span>;
}

describe("LanguageSwitcher", () => {
  let container: HTMLDivElement;
  let root: Root;
  let storage: ReturnType<typeof createMemoryStorage>;
  let origInnerWidth: number;
  let origMatchMedia: typeof window.matchMedia | undefined;

  beforeEach(() => {
    storage = createMemoryStorage();
    vi.stubGlobal("localStorage", storage);
    origInnerWidth = window.innerWidth;
    origMatchMedia = window.matchMedia;
  });

  afterEach(async () => {
    await act(async () => root?.unmount());
    container?.remove();
    Object.defineProperty(window, "innerWidth", {
      configurable: true,
      writable: true,
      value: origInnerWidth,
    });
    if (origMatchMedia) {
      window.matchMedia = origMatchMedia;
    } else {
      delete (window as { matchMedia?: typeof window.matchMedia }).matchMedia;
    }
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  function mockNarrowViewport(narrow: boolean) {
    Object.defineProperty(window, "innerWidth", {
      configurable: true,
      writable: true,
      value: narrow ? 390 : 1280,
    });
    window.matchMedia = vi.fn().mockImplementation((query: string) => ({
      matches: (narrow && query.includes("max-width")) || query.includes("prefers-reduced-motion"),
      media: query,
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      dispatchEvent: vi.fn(),
    }));
  }

  async function renderSwitcher(props: { collapsed?: boolean; dropUp?: boolean } = {}) {
    container = document.createElement("div");
    document.body.append(container);
    root = createRoot(container);
    await act(async () => {
      root.render(
        <I18nProvider>
          <LanguageSwitcher {...props} />
          <ActiveLocaleProbe />
        </I18nProvider>,
      );
    });
  }

  it("renders a visible Languages icon on narrow mobile viewports", async () => {
    mockNarrowViewport(true);
    await renderSwitcher({ dropUp: true });

    const trigger = container.querySelector('button[aria-haspopup="listbox"]');
    expect(trigger).not.toBeNull();
    expect(trigger?.querySelector("svg")).not.toBeNull();
  });

  it("renders icon-only trigger without text when collapsed", async () => {
    mockNarrowViewport(false);
    await renderSwitcher({ collapsed: true, dropUp: true });

    const trigger = container.querySelector('button[aria-haspopup="listbox"]');
    expect(trigger).not.toBeNull();
    expect(trigger?.querySelector("svg")).not.toBeNull();
    expect(trigger?.textContent?.trim()).toBe("");
  });

  it("opens the mobile bottom sheet with dropUp on narrow viewports and switches locale", async () => {
    mockNarrowViewport(true);
    await renderSwitcher({ dropUp: true });

    const trigger = container.querySelector<HTMLButtonElement>('button[aria-haspopup="listbox"]');
    expect(trigger).not.toBeNull();

    await act(async () => {
      trigger?.click();
    });
    await act(async () => {
      await new Promise<void>((resolve) =>
        requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(resolve, 0))),
      );
    });

    const listbox = document.body.querySelector('[role="listbox"]');
    expect(listbox).not.toBeNull();

    const options = Array.from(listbox?.querySelectorAll<HTMLButtonElement>('[role="option"]') ?? []);
    const ukOption = options.find((opt) => opt.textContent?.includes("Українська"));
    expect(ukOption).not.toBeUndefined();

    await act(async () => {
      ukOption?.click();
    });
    await act(async () => {
      await new Promise<void>((resolve) =>
        requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(resolve, 20))),
      );
    });

    expect(container.querySelector('[data-testid="active-locale"]')?.textContent).toBe("uk");
    expect(storage.getItem("hermes-locale")).toBe("uk");
    expect(document.body.querySelector('[role="listbox"]')).toBeNull();
  });
});
