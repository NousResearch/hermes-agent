import { Link } from "react-router";
import type { StatusResponse } from "@/lib/api";
import { sidebarStatusData, type SidebarStatus } from "@/hooks/useSidebarStatus";
import { cn } from "@/lib/utils";
import { useI18n } from "@/i18n";
import { en } from "@/i18n/en";

/** Gateway + session summary for the System sidebar block (no separate strip chrome). */
export function SidebarStatusStrip({ status }: SidebarStatusStripProps) {
  const { t } = useI18n();

  if (status.kind === "loading") {
    return (
      <div className="px-5 py-1.5" aria-hidden>
        <div className="h-2 w-[80%] max-w-full animate-pulse rounded-sm bg-midground/10" />
      </div>
    );
  }

  const data = sidebarStatusData(status);
  const failing = status.kind === "unreachable" || status.kind === "error";
  const gw = statusLine(status, t);
  const { activeSessionsLabel, gatewayStatusLabel } = t.app;

  return (
    <Link
      to="/sessions"
      title={t.app.statusOverview}
      className={cn(
        "block text-left",
        "px-5 pb-2 pt-0.5",
        "text-text-secondary",
        "transition-colors hover:text-midground",
        "focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-midground/40",
        "focus-visible:ring-inset",
      )}
    >
      <div className="flex flex-col gap-1 font-sans text-xs leading-snug tracking-[0.08em]">
        <p className="break-words">
          <span className="text-text-tertiary">{gatewayStatusLabel}</span>{" "}
          <span className={cn("font-medium", gw.tone)}>{gw.label}</span>
        </p>

        <p className="break-words">
          <span className="text-text-tertiary">{activeSessionsLabel}</span>{" "}
          <span
            className={cn(
              "tabular-nums",
              failing ? "text-text-tertiary" : "text-text-secondary",
            )}
            title={
              failing
                ? (t.app.statusUnreachableHint ?? en.app.statusUnreachableHint)
                : undefined
            }
          >
            {data?.active_sessions ?? "—"}
          </span>
        </p>
      </div>
    </Link>
  );
}

function statusLine(
  status: Exclude<SidebarStatus, { kind: "loading" }>,
  t: ReturnType<typeof useI18n>["t"],
): { label: string; tone: string } {
  if (status.kind === "unreachable") {
    return {
      label: t.app.statusUnreachable ?? en.app.statusUnreachable!,
      tone: "text-destructive",
    };
  }
  if (status.kind === "error") {
    return {
      label: t.app.statusUnavailable ?? en.app.statusUnavailable!,
      tone: "text-warning",
    };
  }
  return gatewayLine(status.data, t);
}

export function gatewayLine(
  status: StatusResponse,
  t: ReturnType<typeof useI18n>["t"],
): { label: string; tone: string } {
  const g = t.app.gatewayStrip;
  const byState: Record<string, { label: string; tone: string }> = {
    running: { label: g.running, tone: "text-success" },
    starting: { label: g.starting, tone: "text-warning" },
    startup_failed: { label: g.failed, tone: "text-destructive" },
    // Live: some channels offline. Retained on a dead PID: a watchdog hard-exited a wedged
    // process (gateway_exit_reason names it) — same verdict `hermes gateway status` prints.
    degraded: {
      label: g.degraded ?? en.app.gatewayStrip.degraded!,
      tone: status.gateway_running ? "text-warning" : "text-destructive",
    },
    stopped: { label: g.stopped, tone: "text-muted-foreground" },
  };
  // Alive but housekeeping stopped stamping the heartbeat: 'Running' would be the lie the
  // reporter saw (loop/housekeeping wedged while gateway_state.json still said running).
  if (status.gateway_heartbeat_stale_s != null) {
    return { label: g.heartbeatStale ?? en.app.gatewayStrip.heartbeatStale!, tone: "text-destructive" };
  }
  if (status.gateway_state && byState[status.gateway_state]) {
    return byState[status.gateway_state];
  }
  return status.gateway_running
    ? { label: g.running, tone: "text-success" }
    : { label: g.off, tone: "text-muted-foreground" };
}

interface SidebarStatusStripProps {
  status: SidebarStatus;
}
