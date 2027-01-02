// Cross-window de-dupe for one-shot side-effects (OS notifications, the turn-end
// sound, spoken replies). Every desktop window is its own renderer process, so N
// open windows each independently react to the same backend event. The main
// process is the one place they all share and it handles IPC serially, so it's
// the race-free owner: the first window to claim a key within the interval wins;
// peers see it's taken and stay quiet. Pure + injectable clock, so it's
// unit-testable without Electron.

const DEDUPE_INTERVAL_MS = 1000

// Returns true when `key` was already claimed within its window (caller drops
// this one). Each claim may name its own TTL: a repeat-every-second cue uses
// the tick window, while a shared coalesce key can hold for longer. Self-
// evicting: stale keys are pruned on every call, so the map can't grow.
export function createEventDeduper(intervalMs = DEDUPE_INTERVAL_MS) {
  const lastSeenAt = new Map<string, { at: number; ttl: number }>()

  return function isDuplicate(key: string, now = Date.now(), ttlMs = intervalMs): boolean {
    for (const [k, entry] of lastSeenAt) {
      // A host clock correction can move wall time backwards. Future claims
      // are stale rather than suppressing events until the clock catches up.
      if (now < entry.at || now - entry.at >= entry.ttl) {
        lastSeenAt.delete(k)
      }
    }

    if (lastSeenAt.has(key)) {
      return true
    }

    lastSeenAt.set(key, { at: now, ttl: ttlMs })

    return false
  }
}

// A `speak:<messageId>` cue is seconds of audio keyed by a durable backend
// message id, not an instant beep: the peer's claim can arrive well past the
// 1 s window (the app window hidden under an open HUD is throttled by Chromium
// and its transcript subscription fires late), and the reply was read twice
// (#99717). One reply is one claim for as long as a reply can plausibly play.
export const SPEECH_CLAIM_TTL_MS = 10 * 60_000

// Cross-window arbiter for every ambient cue: `speak:*` keys hold for the
// speech TTL, everything else keeps the tick-sized window.
export function createAmbientClaimArbiter(intervalMs = DEDUPE_INTERVAL_MS, speechTtlMs = SPEECH_CLAIM_TTL_MS) {
  const cues = createEventDeduper(intervalMs)
  const speech = createEventDeduper(speechTtlMs)

  return function owns(key: string, now = Date.now()): boolean {
    return !(key.startsWith('speak:') ? speech(key, now) : cues(key, now))
  }
}
