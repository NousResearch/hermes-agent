import type React from "react";

export type BadgeTone = "neutral" | "accent" | "ok" | "warning" | "danger" | "info";
export type BadgeSeverity = "low" | "medium" | "high" | "critical";

export interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement> {
  tone?: BadgeTone;
  severity?: BadgeSeverity;
}

const TONE_CLASSES: Record<BadgeTone, string> = {
  neutral: "border-line-subtle bg-inset text-content-secondary",
  accent: "border-accent-border/40 bg-accent-tint text-accent-text",
  ok: "border-status-ok-border bg-status-ok-bg text-status-ok-fg",
  warning: "border-status-warning-border bg-status-warning-bg text-status-warning-fg",
  danger: "border-status-danger-border bg-status-danger-bg text-status-danger-fg",
  info: "border-status-info-border bg-status-info-bg text-status-info-fg",
};

const SEVERITY_TONES: Record<BadgeSeverity, BadgeTone> = {
  low: "neutral",
  medium: "warning",
  high: "danger",
  critical: "danger",
};

export function Badge({
  tone,
  severity,
  className,
  children,
  ...props
}: BadgeProps): React.JSX.Element {
  const resolvedTone = severity ? SEVERITY_TONES[severity] : (tone ?? "neutral");

  return (
    <span
      {...props}
      className={[
        "inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium leading-5",
        TONE_CLASSES[resolvedTone],
        className,
      ]
        .filter(Boolean)
        .join(" ")}
      data-severity={severity}
      data-tone={resolvedTone}
    >
      {children}
    </span>
  );
}
