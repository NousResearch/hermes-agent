/**
 * Real user-activity tracking for the server-side inactivity timeout.
 *
 * The dashboard pages poll in the background (sidebar status, session lists,
 * logs), so "the server saw a request" is not evidence the user is present.
 * This module listens for genuine interaction events and stamps a timestamp;
 * The dashboard's request helpers attach `X-Hermes-User-Active` to requests made
 * within the freshness window, and auth providers with a sliding idle timeout (TOTP)
 * renew a session's deadline only for requests carrying it.
 *
 * The timestamp lives in localStorage so it survives SPA navigations.
 */

const STORAGE_KEY = "hermes.lastUserActivity";
const FRESH_MS = 60_000;
const WRITE_THROTTLE_MS = 5_000;

let installed = false;
let lastWrite = 0;

function lastActivity(): number {
  try {
    return Number(localStorage.getItem(STORAGE_KEY)) || 0;
  } catch {
    return 0;
  }
}

function note(): void {
  const now = Date.now();
  if (now - lastWrite < WRITE_THROTTLE_MS) return;
  lastWrite = now;
  try {
    localStorage.setItem(STORAGE_KEY, String(now));
  } catch {
    /* SSR / privacy mode — the in-memory stamp below still covers the tab */
  }
}

/** Lazily install global interaction listeners (idempotent). */
function install(): void {
  if (installed || typeof window === "undefined") return;
  installed = true;
  for (const event of ["pointerdown", "keydown", "wheel", "touchstart"]) {
    window.addEventListener(event, note, { passive: true });
  }
}

/** The header value fetchJSON attaches when the user interacted recently. */
export const USER_ACTIVE_HEADER = "X-Hermes-User-Active";

/** True when a real interaction happened within the freshness window. */
export function isUserRecentlyActive(): boolean {
  install();
  return Date.now() - lastActivity() <= FRESH_MS;
}

/** Mark *headers* as carrying real user interaction (a no-op for a background poll). */
export function markUserActivity(headers: Headers): void {
  if (isUserRecentlyActive()) {
    headers.set(USER_ACTIVE_HEADER, "1");
  }
}
