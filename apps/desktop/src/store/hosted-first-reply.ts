/**
 * Hosted Webapp first-reply receipt (Portal first-use funnel, step `first_reply`).
 *
 * Portal launches a hosted agent's Webapp with the boolean query marker `hermes_launch=1` when its
 * first-use funnel is enabled. Only on `https://<single-label>.agents.nousresearch.com` does this
 * module act on it:
 *
 * - `consumeHostedLaunchMarker()` (boot, before the router mounts) strips the marker from the
 *   address bar with `history.replaceState` (path, other params and the HashRouter hash kept) and
 *   arms this tab for at most 24 hours in sessionStorage. Nothing is sent and nothing identifying
 *   is stored: the armed record is a bare expiry time.
 * - `noteHostedFirstReply()` runs on a live `message.complete` that finished successfully with a
 *   nonempty answer. It disarms first (once per launch, success or not), then sends only with the
 *   profile's explicit shared-metrics opt-in and neither Global Privacy Control nor Do Not Track.
 *
 * The request is a CORS "simple" text/plain POST with the fixed body `first_reply`, credentials
 * included so Portal can resolve its own HttpOnly first-use cookie, no referrer (the agent's host
 * never leaves the tab) and no redirects. Portal answers 204 with an exact-origin ACAO.
 * Self-hosted, local Webapp and native Desktop never arm, so they never send.
 */

import { desktopMetricsEnabled } from './desktop-metrics'

export const HOSTED_LAUNCH_PARAM = 'hermes_launch'
export const HOSTED_FIRST_REPLY_ENDPOINT = 'https://portal.nousresearch.com/api/first-use/reply'
export const HOSTED_FIRST_REPLY_BODY = 'first_reply'
export const HOSTED_LAUNCH_TTL_MS = 24 * 60 * 60 * 1000

const STORAGE_KEY = 'hermes.hostedFirstReply.armedUntil'
const HOSTED_HOST = /^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.agents\.nousresearch\.com$/

interface PrivacyNavigator {
  doNotTrack?: null | string
  globalPrivacyControl?: boolean
}

/** Exactly `https://<one DNS label>.agents.nousresearch.com` on the default port. */
export function isHostedAgentOrigin(location: Pick<Location, 'hostname' | 'port' | 'protocol'>): boolean {
  return location.protocol === 'https:' && location.port === '' && HOSTED_HOST.test(location.hostname.toLowerCase())
}

/** The Webapp renderer in a browser tab, not native Desktop's Electron renderer. */
function isBrowserWebapp(): boolean {
  return typeof window !== 'undefined' && !window.hermesDesktop
}

function privacySignalSet(): boolean {
  const nav = (typeof navigator === 'undefined' ? {} : navigator) as PrivacyNavigator
  const win = (typeof window === 'undefined' ? {} : window) as PrivacyNavigator

  return nav.globalPrivacyControl === true || nav.doNotTrack === '1' || win.doNotTrack === '1'
}

function storage(): null | Storage {
  try {
    return window.sessionStorage
  } catch {
    return null
  }
}

/** Remove a boolean `hermes_launch` from a query string; `null` when it was absent. */
function stripMarker(query: string): null | string {
  const params = new URLSearchParams(query)

  if (!params.has(HOSTED_LAUNCH_PARAM)) {
    return null
  }

  params.delete(HOSTED_LAUNCH_PARAM)
  const rest = params.toString()

  return rest ? `?${rest}` : ''
}

/**
 * Consume the Portal launch marker from the document query or the HashRouter route's query.
 * Returns whether this tab is now armed. Never throws.
 */
export function consumeHostedLaunchMarker(now = Date.now()): boolean {
  try {
    if (!isBrowserWebapp() || !isHostedAgentOrigin(window.location)) {
      return false
    }

    const { hash, pathname, search } = window.location
    const marker = new URLSearchParams(search).get(HOSTED_LAUNCH_PARAM)
    const strippedSearch = stripMarker(search)
    const queryAt = hash.indexOf('?')
    const hashQuery = queryAt >= 0 ? hash.slice(queryAt) : ''
    const hashMarker = new URLSearchParams(hashQuery).get(HOSTED_LAUNCH_PARAM)
    const strippedHashQuery = stripMarker(hashQuery)

    if (strippedSearch === null && strippedHashQuery === null) {
      return false
    }

    const nextHash = strippedHashQuery === null ? hash : `${hash.slice(0, queryAt)}${strippedHashQuery}`
    const nextSearch = strippedSearch ?? search
    window.history.replaceState(window.history.state, '', `${pathname}${nextSearch}${nextHash}`)

    if (marker !== '1' && hashMarker !== '1') {
      return false
    }

    storage()?.setItem(STORAGE_KEY, String(now + HOSTED_LAUNCH_TTL_MS))

    return true
  } catch {
    return false
  }
}

/** Disarm and report whether an unexpired launch was armed. */
function takeArmedLaunch(now: number): boolean {
  const store = storage()
  const raw = store?.getItem(STORAGE_KEY)

  if (raw == null) {
    return false
  }

  store?.removeItem(STORAGE_KEY)
  const until = Number(raw)

  return Number.isFinite(until) && now < until && until - now <= HOSTED_LAUNCH_TTL_MS
}

export interface HostedFirstReplyOptions {
  /** The profile's explicit analytics opt-in; defaults to the shared-metrics gate. */
  consented?: () => boolean
  now?: number
}

/**
 * A live turn finished with a real answer. Sends the first-reply receipt at most once per armed
 * launch; returns whether a request went out. Never throws, never blocks the chat.
 */
export function noteHostedFirstReply({
  consented = desktopMetricsEnabled,
  now = Date.now()
}: HostedFirstReplyOptions = {}): boolean {
  try {
    if (!isBrowserWebapp() || !isHostedAgentOrigin(window.location) || !takeArmedLaunch(now)) {
      return false
    }

    if (privacySignalSet() || !consented()) {
      return false
    }

    void fetch(HOSTED_FIRST_REPLY_ENDPOINT, {
      body: HOSTED_FIRST_REPLY_BODY,
      cache: 'no-store',
      credentials: 'include',
      headers: { 'Content-Type': 'text/plain' },
      keepalive: true,
      method: 'POST',
      mode: 'cors',
      redirect: 'error',
      referrerPolicy: 'no-referrer'
    }).catch(() => undefined)

    return true
  } catch {
    return false
  }
}
