import { ThemeProvider } from "@madronis/themes";
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { ThemeAttributesBridge } from "@/theme/ThemeAttributesBridge";
import { ThemeToggle } from "@/theme/ThemeToggle";
import { expectNoA11yViolations } from "./setup";

describe("ThemeToggle & ThemeAttributesBridge", () => {
  it("toggles Obsidian-Violet Dark -> Light -> System with zero a11y violations", async () => {
    window.localStorage.clear();
    const { container } = render(
      <ThemeProvider config={{ defaultAccent: "purple", defaultMode: "dark" }}>
        <ThemeAttributesBridge />
        <ThemeToggle />
      </ThemeProvider>,
    );

    const toggle = screen.getByRole("button", { name: /Theme:/i });
    expect(document.documentElement.dataset.uxTheme).toBe("dark");
    expect(document.documentElement.dataset.theme).toBe("dark");
    expect(document.documentElement.dataset.uxAccent).toBe("purple");

    fireEvent.click(toggle);
    expect(document.documentElement.dataset.uxTheme).toBe("light");
    expect(document.documentElement.dataset.theme).toBe("light");

    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute("data-theme-preference", "system");

    await expectNoA11yViolations(container);
  });
});
