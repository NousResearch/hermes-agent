type Poll = (signal: AbortSignal) => Promise<unknown>;

/** The dashboard's one polling schedule: run `polls` now, every `intervalMs` while the tab is visible, and
 *  at once when it is shown again. A hidden tab asks nothing, so it cannot keep a hosted agent awake.
 *  Visible means on screen, not focused: a window beside the terminal keeps updating.
 *
 *  A poll still pending skips its own ticks only. Each poll handles its own errors, and checks `signal`
 *  before showing a result: cleanup aborts it on navigation, profile changes and manual refresh.
 *  `now: false` leaves the first read to a caller that already made it. */
export function pollWhileVisible(intervalMs: number, polls: Poll[], { now = true } = {}) {
  const controller = new AbortController();
  const pending = new Set<Poll>();
  const run = () => {
    for (const poll of polls) {
      if (pending.has(poll)) continue;
      pending.add(poll);
      void poll(controller.signal).finally(() => pending.delete(poll));
    }
  };
  const tick = () => {
    if (document.visibilityState === "visible") run();
  };
  // Even in a tab opened in the background, so it is not blank when first shown.
  if (now) run();
  const id = window.setInterval(tick, intervalMs);
  document.addEventListener("visibilitychange", tick);
  return () => {
    controller.abort();
    window.clearInterval(id);
    document.removeEventListener("visibilitychange", tick);
  };
}
