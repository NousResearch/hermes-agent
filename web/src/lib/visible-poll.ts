const READ_LIMIT_MS = 60_000;

type Poll = (signal: AbortSignal, shown: boolean) => Promise<unknown>;

/** The dashboard's one polling schedule: run `polls` now, every `intervalMs` while the tab is visible, and
 *  at once when it is shown again. A hidden tab asks nothing, so it cannot keep a hosted agent awake.
 *  Visible means on screen, not focused: a window beside the terminal keeps updating.
 *
 *  `shown` is true for the read made because the tab came back. Whatever happened meanwhile was never seen,
 *  so that read must refresh all the page displays, not only what differs from the last poll.
 *
 *  A poll still pending skips its own ticks only; if the tab came back meanwhile it runs again when done,
 *  since its answer may predate the return. Each poll handles its own errors, and checks `signal`
 *  before showing a result: cleanup aborts it on navigation, profile changes and manual refresh.
 *  A read that has not ended after a minute is given up the same way, so one stuck connection cannot stop
 *  the page from updating. `now: false` leaves the first read to a caller that already made it. */
export function pollWhileVisible(intervalMs: number, polls: Poll[], { now = true } = {}) {
  let stopped = false;
  const pending = new Map<Poll, () => void>();
  const again = new Set<Poll>();
  const visible = () => document.visibilityState === "visible";
  const start = (poll: Poll, shown: boolean) => {
    if (pending.has(poll)) {
      if (shown) again.add(poll);
      return;
    }
    const read = new AbortController();
    const end = () => {
      if (pending.get(poll) !== end) return;
      window.clearTimeout(limit);
      pending.delete(poll);
      read.abort();
      if (again.delete(poll) && !stopped && visible()) start(poll, true);
    };
    const limit = window.setTimeout(end, READ_LIMIT_MS);
    pending.set(poll, end);
    void poll(read.signal, shown).finally(end);
  };
  const run = (shown: boolean) => {
    for (const poll of polls) start(poll, shown);
  };
  const tick = () => {
    if (visible()) run(false);
  };
  const onVisibility = () => {
    if (visible()) run(true);
  };
  // Even in a tab opened in the background, so it is not blank when first shown.
  if (now) run(false);
  const id = window.setInterval(tick, intervalMs);
  document.addEventListener("visibilitychange", onVisibility);
  return () => {
    stopped = true;
    for (const end of [...pending.values()]) end();
    window.clearInterval(id);
    document.removeEventListener("visibilitychange", onVisibility);
  };
}
