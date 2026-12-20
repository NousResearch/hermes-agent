import type React from "react";
import { createContext, useContext, useEffect, useMemo, useState } from "react";

export type ReducedMotionPreference = "user" | "always" | "never";

export interface MotionProviderProps {
  children: React.ReactNode;
  reducedMotion?: ReducedMotionPreference;
}

export interface MotionContextValue {
  preference: ReducedMotionPreference;
  prefersReducedMotion: boolean;
  shouldReduceMotion: boolean;
}

const MotionContext = createContext<MotionContextValue | null>(null);

function getPrefersReducedMotion(): boolean {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return false;
  }
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

export function MotionProvider({
  children,
  reducedMotion = "user",
}: MotionProviderProps): React.JSX.Element {
  const [prefersReducedMotion, setPrefersReducedMotion] = useState(getPrefersReducedMotion);

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
      return;
    }
    const media = window.matchMedia("(prefers-reduced-motion: reduce)");
    const update = (): void => {
      setPrefersReducedMotion(media.matches);
    };
    update();
    media.addEventListener("change", update);
    return () => {
      media.removeEventListener("change", update);
    };
  }, []);

  const shouldReduceMotion =
    reducedMotion === "always" || (reducedMotion === "user" && prefersReducedMotion);
  const value = useMemo(
    () => ({ preference: reducedMotion, prefersReducedMotion, shouldReduceMotion }),
    [prefersReducedMotion, reducedMotion, shouldReduceMotion],
  );

  return <MotionContext.Provider value={value}>{children}</MotionContext.Provider>;
}

export function useMotion(): MotionContextValue {
  const context = useContext(MotionContext);
  if (!context) {
    throw new Error("useMotion must be used inside MotionProvider.");
  }
  return context;
}
