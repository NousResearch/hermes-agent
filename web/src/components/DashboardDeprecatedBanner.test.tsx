// @vitest-environment jsdom
// The deprecation banner of `hermes dashboard`: shown on every page until dismissed for the session.

import { describe, it, expect, beforeEach, afterEach } from "vitest";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";

import { I18nProvider } from "@/i18n";
import { en } from "@/i18n/en";
import { DashboardDeprecatedBanner, DASHBOARD_DEPRECATED_TEXT } from "./DashboardDeprecatedBanner";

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
});

describe("DashboardDeprecatedBanner", () => {
  it("says the dashboard is deprecated, what replaces it and that hermes update moves it", async () => {
    await render();
    const text = banner()?.textContent ?? "";
    expect(text).toContain("deprecated");
    expect(text).toContain("Webapp and Hermes Desktop");
    expect(text).toContain("`hermes update` moves a running dashboard to the gateway");
    expect(text).toContain("removed in a later release");
  });

  it("keeps the English string and the fallback in step", () => {
    expect(en.app.dashboardDeprecatedBanner).toBe(DASHBOARD_DEPRECATED_TEXT);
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
