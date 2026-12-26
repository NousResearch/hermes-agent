/**
 * This tab's dashboard credential. No page carries it: `hermes dashboard` prints (and opens) a
 * one-use launch link whose page (``/webapp/launch``) leaves it in this tab's sessionStorage, the
 * same slot the Webapp uses. Reloads find it there; it never travels in a URL.
 */

// The dashboard can be served at the root of its host or under a URL prefix when reverse-proxied.
// The Python backend injects ``window.__HERMES_BASE_PATH__`` into index.html from the incoming
// ``X-Forwarded-Prefix`` header so the SPA can address its own URLs without a rebuild. Empty string
// means "served at root".
export function readBasePath(): string {
  if (typeof window === "undefined") return "";
  const raw = window.__HERMES_BASE_PATH__ ?? "";
  if (!raw) return "";
  // Normalise: ensure leading slash, strip trailing slash.
  const withLead = raw.startsWith("/") ? raw : `/${raw}`;
  return withLead.replace(/\/+$/, "");
}

function launchSessionKey(basePath: string): string {
  return `hermes.webapp.session.v1:${JSON.stringify([window.location.origin, basePath])}`;
}

/** Make this tab's launch-link credential the page's session token. True when the page has one. */
export function adoptLaunchSession(basePath: string = readBasePath()): boolean {
  if (window.__HERMES_SESSION_TOKEN__) return true;
  let token = "";
  try {
    token = window.sessionStorage.getItem(launchSessionKey(basePath)) || "";
  } catch {
    /* blocked storage: the tab holds no credential */
  }
  if (token) window.__HERMES_SESSION_TOKEN__ = token;
  return Boolean(token);
}

/** Forget a credential the backend refused (it restarted with a new one): only a new link helps. */
export function dropLaunchSession(basePath: string = readBasePath()): void {
  try {
    window.sessionStorage.removeItem(launchSessionKey(basePath));
  } catch {
    /* blocked storage — nothing kept */
  }
}

/**
 * True when this page holds no session token and is not in gated (OAuth)
 * mode. In gated mode the server intentionally omits the session token —
 * the dashboard API layer authenticates the WS via a single-use ticket —
 * so a missing token there is expected, not an error.
 */
export function isSessionTokenMissing(): boolean {
  return (
    typeof window !== "undefined" &&
    !window.__HERMES_SESSION_TOKEN__ &&
    !window.__HERMES_AUTH_REQUIRED__
  );
}
