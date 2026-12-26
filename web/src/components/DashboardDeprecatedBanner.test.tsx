// @vitest-environment jsdom
// The deprecation banner of `hermes dashboard`: shown on every page until dismissed for the session.

import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";

import { I18nProvider } from "@/i18n";
import { DashboardDeprecatedBanner } from "./DashboardDeprecatedBanner";

let container: HTMLDivElement;
let root: Root;

async function render() {
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
  await act(async () => root.render(<I18nProvider><DashboardDeprecatedBanner /></I18nProvider>));
}

const banner = () => container.querySelector('[data-testid="dashboard-deprecated-banner"]');

beforeEach(() => sessionStorage.clear());
afterEach(async () => {
  await act(async () => root?.unmount());
  container?.remove();
  vi.unstubAllGlobals();
});

describe("DashboardDeprecatedBanner", () => {
  it("shows the preview command even without a translated banner", async () => {
    vi.stubGlobal("localStorage", { getItem: () => "de" });
    await render();
    expect(banner()?.textContent).toContain("`hermes gateway migrate --backends`");
  });

  it("stays dismissed for the browser session", async () => {
    await render();
    const button = banner()?.querySelector("button");
    await act(async () => button?.click());
    expect(banner()).toBeNull();
    await act(async () => root.unmount());
    container.remove();
    await render();
    expect(banner()).toBeNull();
  });
});
