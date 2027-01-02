import type { ReactNode } from "react";

/** The app shell's full-viewport root. Its background is the dashboard
 *  backdrop: the theme's `assets.bg` (ThemeProvider sets it on :root as
 *  `--theme-asset-bg`) painted over the base color, as documented in
 *  extending-the-dashboard.md. It is painted here rather than in the fixed
 *  `backdrop` slot layer because that layer sits at z-0 above the
 *  non-positioned banner stack, so an opaque image there would hide the
 *  banners. Without a `bg` asset the var is unset and only the color shows.
 *  Extracted so the wiring is testable without mounting the full App shell. */
export function ShellFrame({ children, layoutVariant }: ShellFrameProps) {
  return (
    <div
      data-layout-variant={layoutVariant}
      className="flex h-dvh max-h-dvh min-h-0 flex-col overflow-hidden bg-background-base bg-cover bg-center bg-no-repeat text-text-primary antialiased"
      style={{ backgroundImage: "var(--theme-asset-bg, none)" }}
    >
      {children}
    </div>
  );
}

interface ShellFrameProps {
  children: ReactNode;
  layoutVariant: string;
}
