import { atom } from 'nanostores'

import { $apiRequestScope } from '@/api/client'
import { isMissingRpcMethod } from '@/lib/gateway-rpc'
import { requestGatewayForAgent } from '@/store/gateway'
import { $gatewayState } from '@/store/session'

const MAIL_AVAILABILITY_TIMEOUT_MS = 10_000
const MAIL_RETURN_REFRESH_THROTTLE_MS = 60_000
const MAIL_TRANSIENT_RETRY_DELAYS_MS = [15_000, 30_000, 60_000] as const

export interface MailAvailabilityReply {
  available?: boolean
  error_code?: null | string
  view?: unknown
}

export type MailProbeOutcome = 'confirmed' | 'denied' | 'stale' | 'transient'

/**
 * Whether Hermes Mail is enabled for the active connection and profile (for example,
 * staff / granted accounts while the feature is gated). Fails closed to `false` until
 * `hermes_mail.status` confirms access, so non-staff users never see the Mail sidebar entry.
 */
export const $mailAvailable = atom(false)

/** Nav filter: the Mail row shows only when Hermes Mail is enabled for the active account. */
export const mailNavShown =
  (available: boolean) =>
  (item: { id: string }): boolean =>
    available || item.id !== 'mail'

let requestSeq = 0
let confirmedScopeKey: null | string = null
let activeScopeKey: null | string = null

function scopeKeyFor(scope = $apiRequestScope.get()): string {
  return `${scope.connectionId ?? 'local'}:${scope.profile ?? 'default'}`
}

/** Reconcile a `hermes_mail.status` reply for `scopeKey` into `$mailAvailable`. */
export function setMailAvailableFromStatus(
  res: MailAvailabilityReply | null | undefined,
  scopeKey = scopeKeyFor()
): MailProbeOutcome {
  if (scopeKey !== scopeKeyFor()) {
    return 'stale'
  }

  if (res?.available === true && res.view !== undefined) {
    confirmedScopeKey = scopeKey
    $mailAvailable.set(true)

    return 'confirmed'
  }

  if (res?.available === false) {
    confirmedScopeKey = null
    $mailAvailable.set(false)

    return 'denied'
  }

  // Transient outage (`timeout` / `unavailable` without a confirmed view): keep Mail visible only
  // if this exact scope already confirmed access; otherwise stay fail-closed (`false`).
  if (confirmedScopeKey !== scopeKey) {
    $mailAvailable.set(false)
  }

  return 'transient'
}

async function probeMailAvailability(): Promise<MailProbeOutcome> {
  const scope = $apiRequestScope.get()
  const capturedScopeKey = scopeKeyFor(scope)
  const seq = ++requestSeq

  if (activeScopeKey !== capturedScopeKey) {
    activeScopeKey = capturedScopeKey
    confirmedScopeKey = null
    $mailAvailable.set(false)
  }

  try {
    const res = await requestGatewayForAgent<MailAvailabilityReply>(
      scope.connectionId,
      scope.profile ?? 'default',
      'hermes_mail.status',
      {},
      MAIL_AVAILABILITY_TIMEOUT_MS
    )

    if (seq !== requestSeq || scopeKeyFor() !== capturedScopeKey) {
      return 'stale'
    }

    return setMailAvailableFromStatus(res, capturedScopeKey)
  } catch (error) {
    if (seq !== requestSeq || scopeKeyFor() !== capturedScopeKey) {
      return 'stale'
    }

    if (isMissingRpcMethod(error)) {
      confirmedScopeKey = null
      $mailAvailable.set(false)

      return 'denied'
    }

    if (confirmedScopeKey !== capturedScopeKey) {
      $mailAvailable.set(false)
    }

    return 'transient'
  }
}

/** Probe the active gateway scope once to learn whether Hermes Mail is enabled for this user. */
export async function refreshMailAvailability(): Promise<boolean> {
  await probeMailAvailability()

  return $mailAvailable.get()
}

/** Keep `$mailAvailable` synchronized with gateway connection, profile switches, and window focus. */
export function watchMailAvailability(): () => void {
  let lastReturnRefreshAt = -Infinity
  let retryTimer: null | ReturnType<typeof setTimeout> = null
  let retryAttempt = 0
  let stopped = false

  const clearRetry = () => {
    if (retryTimer !== null) {
      clearTimeout(retryTimer)
      retryTimer = null
    }
  }

  const runProbe = (resetRetries: boolean) => {
    if (stopped || $gatewayState.get() !== 'open') {
      return
    }

    if (resetRetries) {
      retryAttempt = 0
    }

    clearRetry()
    const capturedScopeKey = scopeKeyFor()

    void probeMailAvailability().then(outcome => {
      if (stopped || $gatewayState.get() !== 'open' || scopeKeyFor() !== capturedScopeKey) {
        return
      }

      if (outcome === 'transient' && confirmedScopeKey !== capturedScopeKey) {
        const delayMs = MAIL_TRANSIENT_RETRY_DELAYS_MS[retryAttempt]

        if (delayMs !== undefined) {
          retryAttempt += 1
          retryTimer = setTimeout(() => {
            retryTimer = null
            runProbe(false)
          }, delayMs)
        }

        return
      }

      if (outcome === 'confirmed' || outcome === 'denied') {
        retryAttempt = 0
      }
    })
  }

  const unsubGateway = $gatewayState.listen(state => {
    if (state === 'open') {
      runProbe(true)
    } else {
      clearRetry()
    }
  })

  const unsubScope = $apiRequestScope.listen(scope => {
    const nextKey = scopeKeyFor(scope)

    if (nextKey !== activeScopeKey) {
      activeScopeKey = nextKey
      confirmedScopeKey = null
      $mailAvailable.set(false)
      clearRetry()
    }

    runProbe(true)
  })

  const onReturn = () => {
    if (typeof document !== 'undefined' && document.visibilityState === 'hidden') {
      return
    }

    const now = Date.now()

    if (now - lastReturnRefreshAt < MAIL_RETURN_REFRESH_THROTTLE_MS) {
      return
    }

    lastReturnRefreshAt = now
    runProbe(true)
  }

  if (typeof window !== 'undefined') {
    window.addEventListener('focus', onReturn)
  }

  if (typeof document !== 'undefined') {
    document.addEventListener('visibilitychange', onReturn)
  }

  activeScopeKey = scopeKeyFor()
  runProbe(true)

  return () => {
    stopped = true
    clearRetry()
    unsubGateway()
    unsubScope()

    if (typeof window !== 'undefined') {
      window.removeEventListener('focus', onReturn)
    }

    if (typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', onReturn)
    }
  }
}

export function _resetMailAvailabilityForTests(): void {
  requestSeq = 0
  confirmedScopeKey = null
  activeScopeKey = null
  $mailAvailable.set(false)
}
