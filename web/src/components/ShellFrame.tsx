import type { ReactNode } from "react";

/** Paint the image on the root so an opaque backdrop cannot cover the banners.
 *  Themes without artwork fall back to the shell's base color. */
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
