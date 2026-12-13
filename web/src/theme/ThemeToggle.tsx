import { useTheme } from "@madronis/themes";
import { Monitor, Moon, Sun } from "lucide-react";
import type React from "react";

const NEXT_MODE = {
  dark: "light",
  light: "system",
  system: "dark",
} as const;

export interface ThemeToggleProps {
  compact?: boolean;
}

export function ThemeToggle({ compact = false }: ThemeToggleProps): React.JSX.Element {
  const { mode, resolvedTheme, setMode } = useTheme();
  const nextMode = NEXT_MODE[mode];
  const currentLabel = mode === "system" ? `System (${resolvedTheme})` : mode;
  const ariaLabel = `Theme: ${currentLabel}. Switch to ${nextMode}.`;
  const Icon = mode === "system" ? Monitor : mode === "dark" ? Moon : Sun;

  return (
    <button
      aria-label={ariaLabel}
      className="inline-flex items-center justify-center gap-1.5 rounded-md border border-line-subtle bg-surface px-2.5 py-1.5 text-xs font-medium text-content-secondary transition-colors hover:border-accent hover:bg-accent-tint hover:text-content"
      data-theme-preference={mode}
      onClick={() => setMode(nextMode)}
      title={ariaLabel}
      type="button"
    >
      <Icon aria-hidden="true" className="h-4 w-4 shrink-0" strokeWidth={1.8} />
      {compact ? null : <span className="capitalize">{mode}</span>}
    </button>
  );
}
