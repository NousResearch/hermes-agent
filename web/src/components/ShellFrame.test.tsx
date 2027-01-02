// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";

import { ThemeProvider } from "@/themes/context";
import { defaultTheme } from "@/themes/presets";
import { ShellFrame } from "./ShellFrame";

vi.mock("@/lib/api", () => ({
  api: {
    getFontPref: async () => ({}),
    getThemes: async () => ({
      active: "custom",
      themes: [{
        name: "custom",
        definition: { ...defaultTheme, name: "custom", assets: { bg: "/backdrop.png" } },
      }],
    }),
  },
}));

it("paints the active theme's background without a backdrop plugin", async () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: vi.fn() });
  const container = document.createElement("div");
  const root = createRoot(container);
  try {
    await act(async () => root.render(
      <ThemeProvider>
        <ShellFrame layoutVariant="cockpit"><main>page</main></ShellFrame>
      </ThemeProvider>,
    ));
    expect(document.documentElement.style.getPropertyValue("--theme-asset-bg")).toBe('url("/backdrop.png")');
    const shell = container.querySelector<HTMLElement>('[data-layout-variant="cockpit"]');
    expect(shell?.style.backgroundImage).toBe("var(--theme-asset-bg, none)");
  } finally {
    act(() => root.unmount());
    vi.unstubAllGlobals();
  }
});
