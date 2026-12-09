/**
 * Real user-activity tracking for the server-side inactivity timeout.
 *
 * A Webapp page polls constantly in the background (status, sessions, cron,
 * messaging), so "the server saw a request" is not evidence the user is at the
 * keyboard. This module listens for genuine interaction events and stamps a
 * timestamp; `browserFetch` attaches `X-Hermes-User-Active` to requests made
 * within the freshness window, and a gated host's auth provider with a sliding
 * idle timeout (the TOTP provider) renews the sign-in only for those. Without
 * the header the sign-in ended a fixed 30 minutes after login, however active
 * the user was.
 *
 * The timestamp lives in localStorage so it survives a reload.
 */

const STORAGE_KEY = 'hermes.lastUserActivity'
const FRESH_MS = 60_000
const WRITE_THROTTLE_MS = 5_000

let installed = false
let lastWrite = 0

function lastActivity(): number {
  try {
    return Number(localStorage.getItem(STORAGE_KEY)) || 0
  } catch {
    return 0
  }
}

function note(): void {
  const now = Date.now()

  if (now - lastWrite < WRITE_THROTTLE_MS) {return}
  lastWrite = now

  try {
    localStorage.setItem(STORAGE_KEY, String(now))
  } catch {
    /* privacy mode — the in-memory stamp below still covers this page */
  }
}

/** Lazily install the global interaction listeners (idempotent). */
function install(): void {
  if (installed || typeof window === 'undefined') {return}
  installed = true

  for (const event of ['pointerdown', 'keydown', 'wheel', 'touchstart']) {
    window.addEventListener(event, note, {passive: true})
  }
}

/** The header `browserFetch` attaches when the user interacted recently. */
export const USER_ACTIVE_HEADER = 'X-Hermes-User-Active'

/** True when a real interaction happened within the freshness window. */
export function isUserRecentlyActive(): boolean {
  install()

  return Date.now() - lastActivity() <= FRESH_MS
}
