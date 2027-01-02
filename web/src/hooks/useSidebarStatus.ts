import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "@/lib/api";
import type { StatusResponse } from "@/lib/api";
import { ApiError } from "@/lib/api-error";
import { pollWhileVisible } from "@/lib/visible-poll";

const POLL_MS = 10_000;
const UNREACHABLE_THRESHOLD = 2;

export type SidebarStatus =
  | { kind: "loading" }
  | { kind: "live"; data: StatusResponse }
  | { kind: "unreachable"; lastData: StatusResponse | null }
  | { kind: "error"; lastData: StatusResponse | null };

export function sidebarStatusData(status: SidebarStatus): StatusResponse | null {
  if (status.kind === "live") return status.data;
  if (status.kind === "unreachable" || status.kind === "error") return status.lastData;
  return null;
}

/**
 * Light-weight status poll for the app shell (sidebar), built on the shared
 * `pollWhileVisible` scheduler (hidden-tab pause, 60s request cutoff, single-flight,
 * and refresh on return). Tracks consecutive failures so a dead backend flips to
 * `unreachable` and HTTP errors from a responding backend flip to `error`, both
 * retaining the last good snapshot (#50270).
 */
export function useSidebarStatus(): {
  status: SidebarStatus;
  retry: () => void;
} {
  const [status, setStatus] = useState<SidebarStatus>({ kind: "loading" });
  const [retryNonce, setRetryNonce] = useState(0);
  const consecutiveFailures = useRef(0);

  const retry = useCallback(() => {
    setRetryNonce((n) => n + 1);
  }, []);

  useEffect(
    () =>
      pollWhileVisible(POLL_MS, [
        (signal) =>
          api
            .getStatus()
            .then((next) => {
              if (signal.aborted) return;
              consecutiveFailures.current = 0;
              setStatus({ kind: "live", data: next });
            })
            .catch((err: unknown) => {
              if (signal.aborted) return;
              consecutiveFailures.current += 1;
              if (consecutiveFailures.current < UNREACHABLE_THRESHOLD) return;
              const kind = err instanceof ApiError && err.status > 0 ? "error" : "unreachable";
              setStatus((prev) => ({
                kind,
                lastData: sidebarStatusData(prev),
              }));
            }),
      ]),
    [retryNonce],
  );

  return { status, retry };
}
