// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";

import { ThemeProvider, useTheme } from "@/themes/context";
import { defaultTheme } from "@/themes/presets";
import { ShellFrame } from "./ShellFrame";

vi.mock("@/lib/api", () => ({
  api: {
    setTheme: async () => {},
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

function ThemeSwitch() {
  const { setTheme } = useTheme();
  return <button onClick={() => setTheme("default")}>Reset</button>;
}

it("paints the active background and clears it on switching to a theme without artwork", async () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: vi.fn() });
  const container = document.createElement("div");
  const root = createRoot(container);
  try {
    await act(async () => root.render(
      <ThemeProvider>
        <ShellFrame layoutVariant="cockpit"><ThemeSwitch /></ShellFrame>
      </ThemeProvider>,
    ));
    expect(document.documentElement.style.getPropertyValue("--theme-asset-bg")).toBe('url("/backdrop.png")');
    const shell = container.querySelector<HTMLElement>('[data-layout-variant="cockpit"]');
    expect(shell?.style.backgroundImage).toBe("var(--theme-asset-bg, none)");
    act(() => container.querySelector("button")!.click());
    expect(document.documentElement.style.getPropertyValue("--theme-asset-bg")).toBe("");
  } finally {
    act(() => root.unmount());
    vi.unstubAllGlobals();
  }
});
