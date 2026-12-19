import type { RouteDataUse, SharedMetricsConsentResult } from '@hermes/shared'
import { atom } from 'nanostores'

import { captureDesktopMetricsGate, recordOnboarding } from './desktop-metrics'

/** Public page describing exactly what shared metrics contain and how consent windows work. */
export const SHARED_METRICS_DOCS_URL = 'https://hermes-agent.nousresearch.com/docs/developer-guide/relay-shared-metrics'

export type SharedMetricsConsent = SharedMetricsConsentResult

/** The first-run answers, as the two config opt-ins `hermes setup` writes: each sets both. */
export type SharedMetricsChoice = 'off' | 'share'

export const SHARED_METRICS_CHOICES: Record<SharedMetricsChoice, { enabled: boolean; send: boolean }> = {
  share: { enabled: true, send: true },
  off: { enabled: false, send: false }
}

export type SharedMetricsRequester = <T = unknown>(method: string, params?: Record<string, unknown>) => Promise<T>

/**
 * Name the profile on every consent RPC: an unscoped one resolves to the
 * backend's launch home, so on a shared backend the answer landed in another
 * profile's config.yaml and the focused profile's offer never retired (#130714).
 * `custom` is a HERMES_HOME outside profiles/ the backend cannot resolve by
 * name; there the ambient route already is that home.
 */
export function sharedMetricsProfileRequester(
  request: SharedMetricsRequester,
  profile: string
): SharedMetricsRequester {
  return profile === 'custom' ? request : (method, params = {}) => request(method, { ...params, profile })
}

function isConsent(value: unknown): value is SharedMetricsConsent {
  return typeof value === 'object' && value !== null && typeof (value as SharedMetricsConsent).decided === 'boolean'
}

/**
 * The profile's opt-ins, straight from its config.yaml (the backend is the
 * only authority; nothing is latched in the renderer, so an answer given in
 * `hermes setup` and one given here are the same answer). `null` when the
 * backend could not say — an older backend without the method, or a flap —
 * which every caller treats as "don't ask".
 */
export async function readSharedMetricsConsent(request: SharedMetricsRequester): Promise<SharedMetricsConsent | null> {
  try {
    const consent = await request<SharedMetricsConsent>('shared_metrics.status')

    return isConsent(consent) ? consent : null
  } catch {
    return null
  }
}

function isRouteDataUse(value: unknown): value is RouteDataUse {
  const route = value as RouteDataUse

  return (
    typeof value === 'object' &&
    value !== null &&
    typeof route.verified === 'boolean' &&
    typeof route.training?.state === 'string' &&
    typeof route.retention?.state === 'string'
  )
}

/**
 * What each configured route's vendor documents about training on and keeping
 * prompts. A separate read from the usage-stats answer on purpose: that answer
 * never changes a vendor's policy. `null` = an older backend or a flap.
 */
export async function readPrivacyDataUse(request: SharedMetricsRequester): Promise<RouteDataUse[] | null> {
  try {
    const result = await request<{ routes?: unknown }>('privacy.data_use')
    const routes = result?.routes

    return Array.isArray(routes) && routes.every(isRouteDataUse) ? routes : null
  } catch {
    return null
  }
}

/** Write both opt-ins; the backend forces `send` off without `enabled` and reconciles consent. */
export async function saveSharedMetricsConsent(
  request: SharedMetricsRequester,
  flags: { enabled: boolean; send: boolean },
  { firstRun = false }: { firstRun?: boolean } = {}
): Promise<SharedMetricsConsent> {
  const consent = await request<SharedMetricsConsent>('shared_metrics.set', { ...flags, first_run: firstRun })

  if (!isConsent(consent)) {
    throw new Error('Unexpected shared_metrics.set response')
  }

  return consent
}

/**
 * The focused profile's answer, as last read from the backend by the consent
 * host. `null` = not asked yet or the backend could not say (never offer then).
 * A cache of backend truth: the host re-reads it on every profile switch.
 */
export const $sharedMetricsConsent = atom<SharedMetricsConsent | null>(null)

/** The "What is collected" details dialog, opened only by the user from the strip. */
export const $sharedMetricsDetailsOpen = atom(false)

/** Close the details without answering: the offer stays where it was. */
export function closeSharedMetricsDetails(): void {
  $sharedMetricsDetailsOpen.set(false)
}

/** The first-run offer is still unanswered for the focused profile. */
export function sharedMetricsOfferPending(consent: SharedMetricsConsent | null): boolean {
  return consent?.decided === false
}

/** Record a first-run answer; the strip and the dialog retire as soon as the backend reports it decided. */
export async function answerSharedMetricsOffer(
  request: SharedMetricsRequester,
  choice: SharedMetricsChoice,
  profileScope: string
): Promise<void> {
  const applyGate = await captureDesktopMetricsGate(profileScope)
  let consent = await saveSharedMetricsConsent(request, SHARED_METRICS_CHOICES[choice], { firstRun: true })

  // A late answer still withdraws its original cohort, but cannot answer another profile's offer.
  if (!(await applyGate(consent.enabled ? 'on' : 'off'))) {
    // A focus refresh may retire this cohort mid-save. Re-read under a fresh capture:
    // replaying the saved answer instead could resurrect a newer withdrawal.
    const applyCurrent = await captureDesktopMetricsGate(profileScope)
    const current = await readSharedMetricsConsent(request)

    if (!current?.decided || !(await applyCurrent(current.enabled ? 'on' : 'off', current.decided))) {
      return
    }

    consent = current
  }

  recordOnboarding('consent', 'completed')
  $sharedMetricsConsent.set(consent)
  $sharedMetricsDetailsOpen.set(false)
}

/**
 * Send the packaged self-update run main persisted (it survives the restart
 * that applied it). Main keeps the record until the RPC resolves, and its claim
 * makes concurrent callers a no-op. Fire-and-forget: errors are swallowed.
 */
export async function reportPendingUpdateRun(request: SharedMetricsRequester): Promise<void> {
  const updates = window.hermesDesktop?.updates

  try {
    const run = await updates?.takePendingRun?.()

    if (!run) {
      return
    }

    let sent = false

    try {
      await request('shared_metrics.update_run', { ...run })
      sent = true
    } finally {
      await updates?.ackPendingRun?.(sent)
    }
  } catch {
    // Telemetry never surfaces; an unsent record retries on the next attach.
  }
}
