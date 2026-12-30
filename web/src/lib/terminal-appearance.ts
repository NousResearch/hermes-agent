/**
 * Terminal appearance helpers shared by the chat composer's xterm host:
 * theme colors and the layout-width-driven font tiers. Extracted from
 * ChatPage.tsx so the page file can keep shrinking (repo file-size ratchet).
 */

// Colors for the terminal body.  Matches the dashboard's dark teal canvas
// with cream foreground — we intentionally don't pick monokai or a loud
// theme, because the TUI's skin engine already paints the content; the
// terminal chrome just needs to sit quietly inside the dashboard.
export const DEFAULT_TERMINAL_BACKGROUND = "#000000";
export const DEFAULT_TERMINAL_FOREGROUND = "#f0e6d2";

export function buildTerminalTheme(
  background: string,
  foreground: string,
  ansi?: Record<string, string>,
) {
  const theme: Record<string, string> = {
    background,
    foreground,
    cursor: foreground,
    cursorAccent: background,
    selectionBackground:
      foreground.length === 7 ? `${foreground}44` : foreground,
  };
  if (ansi) {
    theme.black = ansi.background ?? background;
    theme.red = ansi.number ?? ansi.keyword ?? foreground;
    theme.green = ansi.string ?? foreground;
    theme.yellow = ansi.operator ?? foreground;
    theme.blue = ansi.function ?? foreground;
    theme.magenta = ansi.variable ?? foreground;
    theme.cyan = ansi.keyword ?? foreground;
    theme.white = ansi.foreground ?? foreground;
    theme.brightBlack = ansi.comment ?? foreground;
    theme.brightRed = ansi.number ?? foreground;
    theme.brightGreen = ansi.string ?? foreground;
    theme.brightYellow = ansi.operator ?? foreground;
    theme.brightBlue = ansi.function ?? foreground;
    theme.brightMagenta = ansi.variable ?? foreground;
    theme.brightCyan = ansi.keyword ?? foreground;
    theme.brightWhite = ansi.foreground ?? foreground;
  }
  return theme;
}

/**
 * CSS width for xterm font tiers.
 *
 * Prefer the terminal host's `clientWidth` — Chrome DevTools device mode often
 * keeps `window.innerWidth` at the full desktop value while the *drawn* layout
 * is phone-sized, which made us pick desktop font sizes (~14px) and look huge.
 */
export function terminalTierWidthPx(host: HTMLElement | null): number {
  if (typeof window === "undefined") return 1280;
  const fromHost = host?.clientWidth ?? 0;
  if (fromHost > 2) return Math.round(fromHost);
  const doc = document.documentElement?.clientWidth ?? 0;
  const vv = window.visualViewport;
  const inner = window.innerWidth;
  const vvw = vv?.width ?? inner;
  const layout = Math.min(inner, vvw, doc > 0 ? doc : inner);
  return Math.max(1, Math.round(layout));
}

export function terminalFontSizeForWidth(layoutWidthPx: number): number {
  if (layoutWidthPx < 300) return 7;
  if (layoutWidthPx < 360) return 8;
  if (layoutWidthPx < 420) return 9;
  if (layoutWidthPx < 520) return 10;
  if (layoutWidthPx < 720) return 11;
  if (layoutWidthPx < 1024) return 12;
  return 14;
}

export function terminalLineHeightForWidth(layoutWidthPx: number): number {
  return layoutWidthPx < 1024 ? 1.02 : 1.15;
}
