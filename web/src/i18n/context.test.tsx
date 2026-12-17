// @vitest-environment jsdom
// The dashboard bundles English only; other languages come from the installed language pack.
// A stored preference only reads the pack (never installs) and survives a missing pack; an
// explicit pick installs first and keeps the current language when anything fails.

import { act, createRef, useImperativeHandle } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const fetchJSON = vi.hoisted(() => vi.fn<(url: string, init?: RequestInit) => Promise<unknown>>());
vi.mock("@/lib/api", () => ({ fetchJSON }));

import { I18nProvider, useI18n } from "./context";
import { en } from "./en";

const STORAGE_KEY = "hermes-locale";
const DE_PACK = { language: { switchTo: "Sprache wechseln" }, unknownSection: { x: "ignored" } };

let container: HTMLDivElement;
let root: Root;
const api = createRef<ReturnType<typeof useI18n>>();

function Probe() {
  const value = useI18n();
  useImperativeHandle(api, () => value, [value]);
  return <span data-testid="label">{value.t.language.switchTo}</span>;
}

async function mount() {
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
  await act(async () => root.render(<I18nProvider><Probe /></I18nProvider>));
}

const label = () => container.querySelector('[data-testid="label"]')?.textContent;
const calls = (method: "GET" | "POST") =>
  fetchJSON.mock.calls.filter(([, init]) => ((init as RequestInit | undefined)?.method ?? "GET") === method);

function servePack(installed: boolean) {
  fetchJSON.mockImplementation(async (url: string, init?: RequestInit) => {
    if (init?.method === "POST") {
      installed = true;
      return { lang: "de" };
    }
    if (url === "/api/i18n/web/de" && installed) return DE_PACK;
    throw new Error("404: The 'de' language pack is not installed.");
  });
}

beforeEach(() => {
  const stored = new Map<string, string>();
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => stored.get(key) ?? null,
    setItem: (key: string, value: string) => { stored.set(key, value); },
  });
  fetchJSON.mockReset();
  vi.spyOn(console, "warn").mockImplementation(() => {});
});

afterEach(async () => {
  await act(async () => root?.unmount());
  container?.remove();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("I18nProvider language packs", () => {
  it("loads an installed pack for a stored preference without installing", async () => {
    localStorage.setItem(STORAGE_KEY, "de");
    servePack(true);
    await mount();

    expect(label()).toBe("Sprache wechseln");
    expect(api.current?.locale).toBe("de");
    expect(calls("POST")).toHaveLength(0);
  });

  it("keeps English and the stored preference when the pack is missing on reload", async () => {
    localStorage.setItem(STORAGE_KEY, "de");
    servePack(false);
    await mount();

    expect(label()).toBe(en.language.switchTo);
    expect(api.current?.locale).toBe("en");
    expect(calls("POST")).toHaveLength(0);
    expect(localStorage.getItem(STORAGE_KEY)).toBe("de");
  });

  it("installs on an explicit pick, then switches and stores it", async () => {
    servePack(false);
    await mount();

    await act(async () => api.current!.setLocale("de"));

    expect(calls("POST")).toHaveLength(1);
    expect(JSON.parse(String((calls("POST")[0][1] as RequestInit).body))).toEqual({ lang: "de" });
    expect(label()).toBe("Sprache wechseln");
    expect(localStorage.getItem(STORAGE_KEY)).toBe("de");
  });

  it("keeps the current language and preference when the install fails", async () => {
    localStorage.setItem(STORAGE_KEY, "en");
    fetchJSON.mockRejectedValue(new Error("502: catalog unreachable"));
    await mount();

    let failure: unknown;
    await act(async () => {
      await api.current!.setLocale("de").catch((err: unknown) => { failure = err; });
    });

    expect(failure).toBeInstanceOf(Error);
    expect(api.current?.locale).toBe("en");
    expect(label()).toBe(en.language.switchTo);
    expect(localStorage.getItem(STORAGE_KEY)).toBe("en");
  });
});
