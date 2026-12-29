import { useEffect, useState } from "react";
import { api } from "@/lib/api";
import type { StatusResponse } from "@/lib/api";
import { pollWhileVisible } from "@/lib/visible-poll";

const POLL_MS = 10_000;

/**
 * Light-weight status poll for the app shell (sidebar). The Status page uses
 * its own faster interval; we keep this slower to avoid duplicate load.
 */
export function useSidebarStatus() {
  const [status, setStatus] = useState<StatusResponse | null>(null);

  useEffect(
    () =>
      pollWhileVisible(POLL_MS, [
        (signal) =>
          api
            .getStatus()
            .then((next) => {
              if (!signal.aborted) setStatus(next);
            })
            .catch(() => {}),
      ]),
    [],
  );

  return status;
}
