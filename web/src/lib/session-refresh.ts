/**
 * Decide whether the paginated sessions list should be silently
 * re-fetched after an overview poll.
 *
 * The dashboard's FastAPI server and a terminal CLI are separate
 * processes that share the same SQLite session DB. There is no
 * inter-process push channel, so the Sessions page polls the 50 newest
 * sessions every few seconds (the "overview" poll). When that poll
 * surfaces a session id at the head of the list that we have not seen
 * before, a new session was created in another process and the
 * paginated list is stale — refresh it.
 *
 * Returns false on the very first poll (no baseline yet) and when
 * either id is null (empty DB / transient empty response), so we never
 * trigger a spurious reload on mount or while the DB is empty.
 */
export function shouldRefreshSessions(
  prevNewestId: string | null,
  currentNewestId: string | null,
): boolean {
  return (
    prevNewestId !== null &&
    currentNewestId !== null &&
    prevNewestId !== currentNewestId
  );
}

type SessionPoll = (signal: AbortSignal) => Promise<void>;

/** One visible-tab schedule per surface. A slow endpoint skips its own ticks only.
 * Cleanup invalidates late responses on navigation, profile changes and manual refresh. */
export function pollSessionData(intervalMs: number, ...loads: SessionPoll[]) {
  const controller = new AbortController();
  const pending = new Set<SessionPoll>();
  const tick = () => {
    if (document.visibilityState !== "visible") return;
    for (const load of loads) {
      if (pending.has(load)) continue;
      pending.add(load);
      void load(controller.signal).finally(() => pending.delete(load));
    }
  };
  tick();
  const id = window.setInterval(tick, intervalMs);
  document.addEventListener("visibilitychange", tick);
  return () => {
    controller.abort();
    window.clearInterval(id);
    document.removeEventListener("visibilitychange", tick);
  };
}
