import { Badge } from "@madronis/react";
import { Activity, Wifi, WifiOff } from "lucide-react";
import type React from "react";
import type { ConnectionState } from "@/api/types";

export interface ConnectionStatusBadgeProps {
  state: ConnectionState;
  latencyMs: number | null;
  version?: string | null;
}

export function ConnectionStatusBadge({
  state,
  latencyMs,
  version,
}: ConnectionStatusBadgeProps): React.JSX.Element {
  const tone =
    state === "connected"
      ? "ok"
      : state === "connecting"
        ? "warning"
        : state === "error"
          ? "danger"
          : "neutral";

  const label =
    state === "connected"
      ? "Gateway Online"
      : state === "connecting"
        ? "Connecting"
        : state === "error"
          ? "Gateway Error"
          : "Offline Mode";

  return (
    <div
      aria-live="polite"
      className="inline-flex flex-wrap items-center gap-2"
      data-connection-state={state}
    >
      <Badge tone={tone}>
        <span className="inline-flex items-center gap-1.5">
          {state === "connected" ? (
            <Wifi aria-hidden="true" className="h-3 w-3" />
          ) : state === "connecting" ? (
            <Activity aria-hidden="true" className="h-3 w-3" />
          ) : (
            <WifiOff aria-hidden="true" className="h-3 w-3" />
          )}
          <span>{label}</span>
        </span>
      </Badge>
      {latencyMs !== null ? (
        <span className="tabular-nums text-xs text-content-muted" title="Last /healthz latency">
          {latencyMs} ms
        </span>
      ) : null}
      {version ? (
        <span className="hidden text-xs text-content-muted sm:inline">v{version}</span>
      ) : null}
    </div>
  );
}
