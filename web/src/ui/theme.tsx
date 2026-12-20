import type React from "react";
import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";

export const HERMES_THEME_STORAGE_KEY = "hermes-theme";

export type ThemeMode = "dark" | "light" | "system";
export type ResolvedTheme = "dark" | "light";
export type ThemeContrast = "standard" | "high";
export type ThemeDensity = "compact" | "standard" | "generous";
export type ThemeAccent = "purple" | "blue" | "teal" | "amber";

export interface ThemeConfig {
  defaultMode?: ThemeMode;
  defaultAccent?: ThemeAccent;
  defaultContrast?: ThemeContrast;
  defaultDensity?: ThemeDensity;
  storageKey?: string;
}

interface ThemeState {
  mode: ThemeMode;
  accent: ThemeAccent;
  contrast: ThemeContrast;
  density: ThemeDensity;
}

export interface ThemeContextValue {
  mode: ThemeMode;
  accent: ThemeAccent;
  contrast: ThemeContrast;
  density: ThemeDensity;
  resolvedTheme: ResolvedTheme;
  setMode: (mode: ThemeMode) => void;
  setAccent: (accent: ThemeAccent) => void;
  setContrast: (contrast: ThemeContrast) => void;
  setDensity: (density: ThemeDensity) => void;
}

const MODES: readonly ThemeMode[] = ["dark", "light", "system"];
const ACCENTS: readonly ThemeAccent[] = ["purple", "blue", "teal", "amber"];
const CONTRASTS: readonly ThemeContrast[] = ["standard", "high"];
const DENSITIES: readonly ThemeDensity[] = ["compact", "standard", "generous"];

const ThemeContext = createContext<ThemeContextValue | null>(null);

function isOneOf<T extends string>(value: unknown, values: readonly T[]): value is T {
  return typeof value === "string" && values.includes(value as T);
}

function getSystemTheme(): ResolvedTheme {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return "dark";
  }
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function readThemeState(storageKey: string, config: ThemeConfig): ThemeState {
  const defaults: ThemeState = {
    mode: config.defaultMode ?? "dark",
    accent: config.defaultAccent ?? "purple",
    contrast: config.defaultContrast ?? "standard",
    density: config.defaultDensity ?? "standard",
  };

  if (typeof window === "undefined") {
    return defaults;
  }

  try {
    const raw = window.localStorage.getItem(storageKey);
    if (!raw) {
      return defaults;
    }
    const parsed: unknown = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object") {
      return defaults;
    }
    const stored = parsed as Record<string, unknown>;
    const mode = stored.mode;
    const accent = stored.accent;
    const contrast = stored.contrast;
    const density = stored.density;
    return {
      mode: isOneOf(mode, MODES) ? mode : defaults.mode,
      accent: isOneOf(accent, ACCENTS) ? accent : defaults.accent,
      contrast: isOneOf(contrast, CONTRASTS) ? contrast : defaults.contrast,
      density: isOneOf(density, DENSITIES) ? density : defaults.density,
    };
  } catch {
    return defaults;
  }
}

export interface ThemeProviderProps {
  config?: ThemeConfig;
  children: React.ReactNode;
}

export function ThemeProvider({ config = {}, children }: ThemeProviderProps): React.JSX.Element {
  const storageKey = config.storageKey ?? HERMES_THEME_STORAGE_KEY;
  const [state, setState] = useState<ThemeState>(() => readThemeState(storageKey, config));
  const [systemTheme, setSystemTheme] = useState<ResolvedTheme>(getSystemTheme);

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
      return;
    }
    const media = window.matchMedia("(prefers-color-scheme: dark)");
    const update = (): void => {
      setSystemTheme(media.matches ? "dark" : "light");
    };
    update();
    media.addEventListener("change", update);
    return () => {
      media.removeEventListener("change", update);
    };
  }, []);

  useEffect(() => {
    try {
      window.localStorage.setItem(storageKey, JSON.stringify(state));
    } catch {
      // Persistence is best-effort when storage is unavailable.
    }
  }, [state, storageKey]);

  const setMode = useCallback((mode: ThemeMode) => {
    setState((previous) => ({ ...previous, mode }));
  }, []);
  const setAccent = useCallback((accent: ThemeAccent) => {
    setState((previous) => ({ ...previous, accent }));
  }, []);
  const setContrast = useCallback((contrast: ThemeContrast) => {
    setState((previous) => ({ ...previous, contrast }));
  }, []);
  const setDensity = useCallback((density: ThemeDensity) => {
    setState((previous) => ({ ...previous, density }));
  }, []);

  const resolvedTheme: ResolvedTheme = state.mode === "system" ? systemTheme : state.mode;
  const contextValue = useMemo(
    () => ({
      ...state,
      resolvedTheme,
      setMode,
      setAccent,
      setContrast,
      setDensity,
    }),
    [resolvedTheme, setAccent, setContrast, setDensity, setMode, state],
  );

  return <ThemeContext.Provider value={contextValue}>{children}</ThemeContext.Provider>;
}

export function useTheme(): ThemeContextValue {
  const context = useContext(ThemeContext);
  if (!context) {
    throw new Error("useTheme must be used inside ThemeProvider.");
  }
  return context;
}
