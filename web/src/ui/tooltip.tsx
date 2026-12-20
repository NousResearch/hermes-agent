import type React from "react";
import { createContext, useContext, useMemo } from "react";

export interface TooltipProviderProps {
  children: React.ReactNode;
  delayDuration?: number;
}

export interface TooltipContextValue {
  delayDuration: number;
}

const TooltipContext = createContext<TooltipContextValue | null>(null);

export function TooltipProvider({
  children,
  delayDuration = 300,
}: TooltipProviderProps): React.JSX.Element {
  const value = useMemo(() => ({ delayDuration }), [delayDuration]);
  return <TooltipContext.Provider value={value}>{children}</TooltipContext.Provider>;
}

export function useTooltip(): TooltipContextValue {
  const context = useContext(TooltipContext);
  if (!context) {
    throw new Error("useTooltip must be used inside TooltipProvider.");
  }
  return context;
}
