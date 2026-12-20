import { X } from "lucide-react";
import type React from "react";
import { createContext, useCallback, useContext, useMemo, useRef, useState } from "react";

export type ToastTone = "info" | "success" | "warning" | "danger";

export interface ToastInput {
  title?: React.ReactNode;
  description?: React.ReactNode;
  tone?: ToastTone;
}

export interface ToastItem extends ToastInput {
  id: string;
}

export interface ToastContextValue {
  toasts: ToastItem[];
  toast: (input: ToastInput | string) => string;
  dismiss: (id: string) => void;
}

const ToastContext = createContext<ToastContextValue | null>(null);

const TONE_CLASSES: Record<ToastTone, string> = {
  info: "border-status-info-border bg-status-info-bg text-status-info-fg",
  success: "border-status-ok-border bg-status-ok-bg text-status-ok-fg",
  warning: "border-status-warning-border bg-status-warning-bg text-status-warning-fg",
  danger: "border-status-danger-border bg-status-danger-bg text-status-danger-fg",
};

export interface ToastProviderProps {
  children: React.ReactNode;
}

export function ToastProvider({ children }: ToastProviderProps): React.JSX.Element {
  const [toasts, setToasts] = useState<ToastItem[]>([]);
  const sequence = useRef(0);

  const dismiss = useCallback((id: string) => {
    setToasts((current) => current.filter((item) => item.id !== id));
  }, []);

  const toast = useCallback((input: ToastInput | string) => {
    sequence.current += 1;
    const id = `toast-${sequence.current}`;
    const item = typeof input === "string" ? { title: input } : input;
    setToasts((current) => [...current, { ...item, id }]);
    return id;
  }, []);

  const value = useMemo(() => ({ toasts, toast, dismiss }), [dismiss, toast, toasts]);

  return <ToastContext.Provider value={value}>{children}</ToastContext.Provider>;
}

export function useToast(): ToastContextValue {
  const context = useContext(ToastContext);
  if (!context) {
    throw new Error("useToast must be used inside ToastProvider.");
  }
  return context;
}

export function Toaster(): React.JSX.Element | null {
  const context = useContext(ToastContext);
  if (!context || context.toasts.length === 0) {
    return null;
  }

  return (
    <section
      aria-label="Notifications"
      aria-live="polite"
      className="pointer-events-none fixed right-4 bottom-4 z-50 flex w-[min(20rem,calc(100vw-2rem))] flex-col gap-2"
    >
      {context.toasts.map((item) => {
        const tone = item.tone ?? "info";
        return (
          <div
            className={[
              "pointer-events-auto flex items-start gap-2 rounded-lg border px-3 py-2.5 text-xs shadow-overlay",
              TONE_CLASSES[tone],
            ].join(" ")}
            data-tone={tone}
            key={item.id}
          >
            <div className="min-w-0 flex-1">
              {item.title ? <p className="m-0 text-sm font-semibold">{item.title}</p> : null}
              {item.description ? (
                <p className="m-0 mt-0.5 leading-relaxed">{item.description}</p>
              ) : null}
            </div>
            <button
              aria-label="Dismiss notification"
              className="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded border border-transparent text-current hover:border-current/30 hover:bg-current/10"
              onClick={() => context.dismiss(item.id)}
              type="button"
            >
              <X aria-hidden="true" className="h-3 w-3" />
            </button>
          </div>
        );
      })}
    </section>
  );
}
