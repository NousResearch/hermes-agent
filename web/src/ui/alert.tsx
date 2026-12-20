import { CheckCircle2, Info, ShieldAlert, X, XCircle } from "lucide-react";
import type React from "react";

export type AlertTone = "info" | "success" | "warning" | "danger";

export interface AlertProps {
  title?: React.ReactNode;
  description: React.ReactNode;
  tone?: AlertTone;
  onDismiss?: () => void;
  className?: string;
}

const TONE_CLASSES: Record<AlertTone, string> = {
  info: "border-status-info-border bg-status-info-bg text-status-info-fg",
  success: "border-status-ok-border bg-status-ok-bg text-status-ok-fg",
  warning: "border-status-warning-border bg-status-warning-bg text-status-warning-fg",
  danger: "border-status-danger-border bg-status-danger-bg text-status-danger-fg",
};

export function Alert({
  title,
  description,
  tone = "info",
  onDismiss,
  className,
}: AlertProps): React.JSX.Element {
  const Icon =
    tone === "danger"
      ? XCircle
      : tone === "warning"
        ? ShieldAlert
        : tone === "success"
          ? CheckCircle2
          : Info;

  return (
    <div
      className={[
        "flex items-start gap-2.5 rounded-lg border px-3.5 py-3 text-xs shadow-sm",
        TONE_CLASSES[tone],
        className,
      ]
        .filter(Boolean)
        .join(" ")}
      data-tone={tone}
      role={tone === "danger" ? "alert" : "status"}
    >
      <Icon aria-hidden="true" className="mt-0.5 h-4 w-4 shrink-0" />
      <div className="min-w-0 flex-1">
        {title ? <p className="m-0 text-sm font-semibold">{title}</p> : null}
        <div
          className={title ? "mt-0.5 break-words leading-relaxed" : "break-words leading-relaxed"}
        >
          {description}
        </div>
      </div>
      {onDismiss ? (
        <button
          aria-label="Dismiss alert"
          className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded border border-transparent text-current hover:border-current/30 hover:bg-current/10"
          onClick={onDismiss}
          type="button"
        >
          <X aria-hidden="true" className="h-3.5 w-3.5" />
        </button>
      ) : null}
    </div>
  );
}
