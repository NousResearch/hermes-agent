import { useEffect } from "react";
import { api } from "@/lib/api";
import { pollWhileVisible } from "@/lib/visible-poll";

const POLL_MS = 3_000;

/**
 * Reload the Channels page when its list moved underneath it: a platform plugin the background
 * default install or another terminal added, a platform toggled elsewhere, the gateway coming up.
 * Desktop gets the same digest pushed as `platforms.changed`; the dashboard has no such push channel
 * for this page, so it polls the stat-cheap signature while the tab is visible (and once on return)
 * and runs `reload` only when it differs from `loaded`, the signature of the list on screen.
 * No poll before the first load returned a signature (an older backend sends none).
 */
export function usePlatformsSignaturePoll(loaded: string | null, reload: () => Promise<unknown>) {
  useEffect(() => {
    if (!loaded) return;
    return pollWhileVisible(POLL_MS, [async (signal) => {
      try {
        const { signature } = await api.getMessagingPlatformsSignature();
        if (!signal.aborted && signature !== loaded) await reload();
      } catch {
        // A dropped poll is retried on the next tick; the page keeps what it shows.
      }
    }], { now: false });
  }, [loaded, reload]);
}
