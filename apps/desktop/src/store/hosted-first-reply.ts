/**
 * Hosted Webapp first-reply receipt (Portal first-use funnel, step `first_reply`).
 *
 * Portal launches a hosted agent's Webapp with the boolean query marker `hermes_launch=1` when its
 * first-use funnel is enabled. Off unless the bundle was built with the deploy switch
 * (`hostedReceiptDeployed`). Only on `https://<single-label>.agents.nousresearch.com` (production)
 * or `https://<single-label>.agents.staging-nousresearch.com` (staging) does this module act on it:
 *
 * - `consumeHostedLaunchMarker()` (boot, before the router mounts) strips the marker from the
 *   address bar with `history.replaceState` (path, other params and the HashRouter hash kept) and
 *   arms this tab for at most 24 hours in sessionStorage. The armed record is a bare expiry time.
 * - Only a turn this tab submitted counts: its admission id must be reported by this renderer's own
 *   canonical `prompt.submit` (`observeCanonicalAdmissions`). A completion that lands before its
 *   admission receipt is held until the receipt arrives. Cron, other tabs, messaging and
 *   completions with no admission id never count.
 * - The marker can be forged, and shared metrics is a separate, anonymous consent, so neither
 *   authorizes this account-linked request. The first qualifying reply asks this tab's user once
 *   (localized notice, default off). Allow sends; "No thanks" or dismissing disarms and nothing
 *   is sent. Nothing is remembered beyond this tab's arm.
 * - Global Privacy Control or Do Not Track: never armed, never asked, never sent.
 *
 * The request is a CORS-simple POST. The browser adds this tab's `Origin`; the body is the fixed
 * text/plain `first_reply`; `credentials: 'include'` carries Portal's own cookies so Portal resolves
 * the account from its HttpOnly cookie. No referrer, no redirects, no identifiers or message
 * content. It goes to the Portal of the tab's own zone (`hostedReceiptEndpoint`). Portal answers 204
 * with an exact-origin ACAO. Self-hosted, local Webapp and native
 * Desktop never arm, so they never ask or send.
 */

import { observeCanonicalAdmissions } from '@/api/canonical-protocol'
import { translateNow } from '@/i18n'
import { isBrowserHostedDesktop } from '@/lib/platform'

import { dismissNotification, notify } from './notifications'

export const HOSTED_LAUNCH_PARAM = 'hermes_launch'
/** Portal's receipt route per hosted zone: a tab only ever reports to its own environment's Portal. */
export const HOSTED_FIRST_REPLY_ENDPOINTS = {
  'agents.nousresearch.com': 'https://portal.nousresearch.com/api/first-use/reply',
  'agents.staging-nousresearch.com': 'https://portal.staging-nousresearch.com/api/first-use/reply'
} as const
type HostedZone = keyof typeof HOSTED_FIRST_REPLY_ENDPOINTS
export const HOSTED_FIRST_REPLY_BODY = 'first_reply'
export const HOSTED_LAUNCH_TTL_MS = 24 * 60 * 60 * 1000
export const HOSTED_RECEIPT_NOTICE_ID = 'hosted-first-reply-permission'

const ARMED_KEY = 'hermes.hostedFirstReply.armedUntil'

/**
 * Deploy switch, off by default: only a Webapp bundle built with
 * `VITE_HOSTED_FIRST_REPLY_RECEIPT=1` ever arms, asks or sends. Without it the marker is still
 * stripped from the address bar and nothing else happens.
 */
export function hostedReceiptDeployed(): boolean {
  return import.meta.env.VITE_HOSTED_FIRST_REPLY_RECEIPT === '1'
}
const ADMISSIONS_CAP = 64
const HOSTED_HOST = /^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.(agents\.(?:staging-)?nousresearch\.com)$/

interface PrivacyNavigator {
  doNotTrack?: null | string
  globalPrivacyControl?: boolean
}

/** Admission ids this tab's own submits were accepted as, until their completion arrives. */
const ownAdmissions = new Set<string>()
/** Successful completions whose admission receipt had not arrived yet. */
const earlyCompletions = new Set<string>()
/** A qualifying reply happened and waits on the user's answer. */
let replyAwaitingAnswer = false

/**
 * Portal's receipt endpoint for exactly `https://<one DNS label>.agents.nousresearch.com` (production)
 * or `https://<one DNS label>.agents.staging-nousresearch.com` (staging) on the default port, else
 * `null`. Production tabs never report to staging Portal and vice versa.
 */
export function hostedReceiptEndpoint(location: Pick<Location, 'hostname' | 'port' | 'protocol'>): null | string {
  if (location.protocol !== 'https:' || location.port !== '') {
    return null
  }

  const zone = HOSTED_HOST.exec(location.hostname.toLowerCase())?.[1] as HostedZone | undefined

  return zone ? HOSTED_FIRST_REPLY_ENDPOINTS[zone] : null
}

export function isHostedAgentOrigin(location: Pick<Location, 'hostname' | 'port' | 'protocol'>): boolean {
  return hostedReceiptEndpoint(location) !== null
}

/**
 * A browser tab (not native Desktop's Electron renderer) on a hosted agent origin. The Webapp's
 * browser bridge installs `window.hermesDesktop` too, so the renderer host decides, not that global.
 */
function hostedWebappTab(): boolean {
  return typeof window !== 'undefined' && isBrowserHostedDesktop() && isHostedAgentOrigin(window.location)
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

function addBounded(set: Set<string>, value: string): void {
  set.add(value)

  for (const oldest of set) {
    if (set.size <= ADMISSIONS_CAP) {
      break
    }

    set.delete(oldest)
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

function disarm(): void {
  replyAwaitingAnswer = false
  ownAdmissions.clear()
  earlyCompletions.clear()
  storage()?.removeItem(ARMED_KEY)
}

/** An unexpired arm within the 24h cap; anything else is cleared. */
function armed(now: number): boolean {
  const raw = storage()?.getItem(ARMED_KEY)

  if (raw == null) {
    return false
  }

  const until = Number(raw)

  if (hostedReceiptDeployed() && Number.isFinite(until) && now < until && until - now <= HOSTED_LAUNCH_TTL_MS) {
    return true
  }

  disarm()

  return false
}

/**
 * Consume the Portal launch marker from the document query or the HashRouter route's query.
 * Returns whether this tab is now armed. Never throws.
 */
export function consumeHostedLaunchMarker(now = Date.now()): boolean {
  try {
    if (!hostedWebappTab()) {
      return false
    }

    if (!hostedReceiptDeployed() || privacySignalSet()) {
      disarm()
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
    window.history.replaceState(window.history.state, '', `${pathname}${strippedSearch ?? search}${nextHash}`)

    if (!hostedReceiptDeployed() || (marker !== '1' && hashMarker !== '1') || privacySignalSet()) {
      return false
    }

    storage()?.setItem(ARMED_KEY, String(now + HOSTED_LAUNCH_TTL_MS))

    return true
  } catch {
    return false
  }
}

function sendReceipt(): void {
  disarm()
  const endpoint = hostedReceiptEndpoint(window.location)

  if (!endpoint) {
    return
  }

  void fetch(endpoint, {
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
}

/** The user's answer to the receipt notice. Allow sends once; anything else sends nothing. */
export function answerHostedReceipt(allow: boolean, now = Date.now()): boolean {
  let sent = false

  try {
    if (allow && replyAwaitingAnswer && hostedWebappTab() && armed(now) && !privacySignalSet()) {
      sendReceipt()
      sent = true
    } else {
      disarm()
    }
  } catch {
    disarm()
  }

  // After deciding: dismissing fires onDismiss, which re-enters here as a no-op decline.
  dismissNotification(HOSTED_RECEIPT_NOTICE_ID)

  return sent
}

function askForPermission(): void {
  if (replyAwaitingAnswer) {
    return
  }

  replyAwaitingAnswer = true
  notify({
    id: HOSTED_RECEIPT_NOTICE_ID,
    kind: 'info',
    icon: 'link',
    title: translateNow('sharedMetrics.hostedReceipt.title'),
    message: translateNow('sharedMetrics.hostedReceipt.body'),
    action: { label: translateNow('sharedMetrics.hostedReceipt.allow'), onClick: () => answerHostedReceipt(true) },
    secondaryAction: {
      label: translateNow('sharedMetrics.hostedReceipt.decline'),
      onClick: () => answerHostedReceipt(false)
    },
    onDismiss: () => {
      if (replyAwaitingAnswer) {
        answerHostedReceipt(false)
      }
    },
    durationMs: 0,
    persistent: true
  })
}

function qualify(now: number): void {
  if (!hostedWebappTab() || !armed(now)) {
    return
  }

  if (privacySignalSet()) {
    disarm()

    return
  }

  askForPermission()
}

/** This renderer's own `prompt.submit` was accepted as `admissionId` (queued or started). */
export function noteHostedAdmission(admissionId: string, status: string, now = Date.now()): void {
  if (!admissionId || (status !== 'queued' && status !== 'started')) {
    return
  }

  try {
    if (!hostedWebappTab() || !armed(now)) {
      return
    }

    if (earlyCompletions.delete(admissionId)) {
      qualify(now)

      return
    }

    addBounded(ownAdmissions, admissionId)
  } catch {
    // Telemetry never surfaces.
  }
}

/**
 * A live turn finished successfully with a nonempty answer (message-stream.ts). It counts only
 * when `admissionId` is one of this tab's own submits; returns whether it qualified now.
 */
export function noteHostedFirstReply(admissionId: string | undefined, now = Date.now()): boolean {
  try {
    if (!admissionId || !hostedWebappTab() || !armed(now)) {
      return false
    }

    if (!ownAdmissions.delete(admissionId)) {
      // Unknown so far: another tab's, cron's, or ours with its receipt still in flight.
      addBounded(earlyCompletions, admissionId)

      return false
    }

    qualify(now)

    return true
  } catch {
    return false
  }
}

/** Test seam: forget in-memory admissions and any pending answer. */
export function resetHostedFirstReplyForTests(): void {
  replyAwaitingAnswer = false
  ownAdmissions.clear()
  earlyCompletions.clear()
}

observeCanonicalAdmissions((admissionId, status) => noteHostedAdmission(admissionId, status))
