import { useEffect, useState } from 'react'

import { getStatus } from '@/hermes'
import {
  evaluateRuntimeReadiness,
  invalidateRuntimeReadinessCache,
  type RuntimeReadinessResult
} from '@/lib/runtime-readiness'
import { isSignedOutStatus } from '@/lib/signed-out-status'
import {
  invalidateFreeTierCache,
  refreshFreeTierStatus,
  resetFreeTierStatus,
  setFreeTierRoute
} from '@/store/free-tier'
import { $setupReadyTick } from '@/store/live-sync'
import { $desktopOnboarding, isLocalRuntimeUnavailable, settleLocalRuntimeNotice } from '@/store/onboarding'
import { $currentModel } from '@/store/session'
import { hasMessagingGatewayPlatform, setMessagingGatewayPlatformsEnabled } from '@/store/sidebar-messaging'
import type { StatusResponse } from '@/types/hermes'

// Statusbar health is ambient chrome, not live data — nothing the user acts on
// within seconds. 60s + an actively-viewed check keeps traffic low; focus and
// visibility listeners refresh on return unless the last read is still fresh.
const REFRESH_MS = 60_000
// A return (focus + visibilitychange fire together; alt-tab bursts repeat them)
// within this long of a successful read reuses it instead of re-reading.
const RETURN_FRESH_MS = 20_000

// Re-check delays while the local model server stays down. Each check of an enabled server asks the
// backend to boot it and waits up to ~8 s; a server that cannot boot (no staged model, crashing
// engine) would pay that every tick, so the gap grows to a 5-minute cap. A model switch or a ready
// answer resets it; focus returns and `setup.ready` still check at once.
const LOCAL_DOWN_RECHECK_MS = [60_000, 120_000, 300_000]

// The scope the cached free-tier verdict was read under. Module-level because
// $freeTierStatus is one app-wide atom, not per hook instance.
let freeTierScope: string | undefined

type GatewayRequester = <T = unknown>(method: string, params?: Record<string, unknown>) => Promise<T>

export function useStatusSnapshot(
  gatewayState: string | undefined,
  requestGateway: GatewayRequester,
  gatewayScope: string = ''
): { inferenceStatus: RuntimeReadinessResult | null; statusSnapshot: StatusResponse | null } {
  const [statusSnapshot, setStatusSnapshot] = useState<StatusResponse | null>(null)
  const [inferenceStatus, setInferenceStatus] = useState<RuntimeReadinessResult | null>(null)

  useEffect(() => {
    let cancelled = false
    let timer: number | undefined
    // Whether this run has published an authoritative readiness verdict. The
    // tick's callback cannot read the state it belongs to, and the flag's
    // lifetime is exactly this run's — the same run that clears the status on
    // entry — so the two can never disagree.
    let readinessAnswered = false
    // Consecutive "local model server down" verdicts, and when the next re-check is due.
    let localDownStreak = 0
    let localRecheckAt = 0
    let statusReadAt = -Infinity
    let statusReading = false
    // Readiness keeps its own clock and one shared in-flight round: a fresh
    // status (a status-only tick) says nothing about how old the verdict is.
    let readinessReadAt = -Infinity
    let readinessReading: Promise<void> | null = null
    let readinessRerun = false

    const resetLocalBackoff = () => {
      localDownStreak = 0
      localRecheckAt = 0
    }

    const publishInferenceStatus = (next: RuntimeReadinessResult | null): void => {
      // A down local model server is not settled: it may be starting, so the tick keeps checking,
      // on a growing gap.
      const localDown = next !== null && isLocalRuntimeUnavailable(next)
      readinessAnswered = next !== null && !localDown

      if (localDown) {
        localRecheckAt = Date.now() + LOCAL_DOWN_RECHECK_MS[Math.min(localDownStreak, LOCAL_DOWN_RECHECK_MS.length - 1)]
        localDownStreak += 1
      } else {
        resetLocalBackoff()
      }

      setInferenceStatus(next)
    }

    const readinessDue = () => !readinessAnswered && Date.now() >= localRecheckAt

    // Status and inference readiness belong to one backend. A source switch
    // can keep gatewayState="open" throughout, so clear the previous source's
    // snapshot and start a fresh scoped request explicitly.
    setStatusSnapshot(null)
    setMessagingGatewayPlatformsEnabled(false)
    publishInferenceStatus(null)

    // The free-tier verdict belongs to one profile too. Drop it on a real switch
    // only: a flap on the same scope keeps the last answer (refreshFreeTierStatus).
    if (freeTierScope !== undefined && freeTierScope !== gatewayScope) {
      resetFreeTierStatus()
    }

    freeTierScope = gatewayScope

    const scopeCacheKey = gatewayScope.includes('\0')
      ? (() => {
          const [conn, prof] = gatewayScope.split('\0')

          return `${conn.trim()}\0${(prof ?? '').trim() || 'default'}`
        })()
      : gatewayScope.trim() || undefined

    // A closed/connecting gateway cannot have an authoritative live-runtime
    // result. Clear readiness before starting the REST status leg so a hung
    // getStatus() cannot leave a stale "ready" state visible after disconnect.
    if (gatewayState !== 'open') {
      invalidateRuntimeReadinessCache()
      invalidateFreeTierCache()
      publishInferenceStatus(null)
    }

    const scheduleRefresh = () => {
      if (!cancelled) {
        // Readiness rides the tick only while there is still no authoritative
        // answer to show. A round that came back a transport fallback leaves a
        // null status, which reads as "checking" — and the only other triggers
        // are seams this window may never cross again, so a gateway flap
        // outliving one seam would pin the chip for good. Once a verdict
        // exists the tick stays status-only, keeping the ambient poll cheap.
        timer = window.setTimeout(() => void refresh({ readiness: readinessDue() }), REFRESH_MS)
      }
    }

    const isViewed = () =>
      // macOS commonly leaves an occluded BrowserWindow `visible`; focus is
      // the missing signal that prevents status + readiness RPCs while the
      // user is working in another app.
      document.visibilityState === 'visible' && document.hasFocus()

    // Inference readiness + the free-tier verdict. Not on the periodic tick:
    // both change only at seams the backend announces (`setup.ready` at boot)
    // or that this window crosses (open, return from another app), so they
    // run once per seam instead of every 60s.
    // Returns share a pending round. A change signal (`setup.ready`, OAuth
    // success) may postdate that round's reads, so it queues one more after it.
    const refreshReadiness = (change = false): Promise<void> => {
      if (gatewayState !== 'open') {
        return Promise.resolve()
      }

      readinessReadAt = Date.now()

      if (readinessReading) {
        readinessRerun ||= change

        return readinessReading
      }

      if (change && scopeCacheKey) {
        invalidateRuntimeReadinessCache(`${scopeCacheKey}\0`)
        invalidateFreeTierCache(scopeCacheKey)
      }

      readinessReading = readReadiness(change).finally(() => {
        readinessReading = null

        if (readinessRerun && !cancelled) {
          readinessRerun = false

          return refreshReadiness(true)
        }
      })

      return readinessReading
    }

    const readReadiness = async (bypassCache = false) => {
      const cacheOptions = scopeCacheKey ? { cacheKey: scopeCacheKey, maxAgeMs: bypassCache ? 0 : 30_000 } : undefined
      // The free-tier verdict is a local, zero-network read that writes
      // straight to its own store and swallows its failures — nothing here
      // waits on it or reads the result. Unlike the readiness publish below,
      // its write happens inside the store, so hand it this run's liveness: a
      // reply that lands after a source/profile switch must not repaint the
      // shared atom the new run already answered.
      const [inferenceResult] = await Promise.allSettled([
        evaluateRuntimeReadiness(requestGateway, cacheOptions),
        refreshFreeTierStatus(requestGateway, () => !cancelled, undefined, cacheOptions)
      ])

      if (cancelled || inferenceResult.status !== 'fulfilled') {
        return
      }

      const inference = inferenceResult.value

      if (inference.source !== 'fallback') {
        // runtime_check/setup_status returned an authoritative boolean.
        // A fallback means both RPCs failed or returned no boolean, so it
        // is a transient/unknown transport state, not proof that inference
        // became unconfigured. Keep the last authoritative result instead
        // of flashing "Inference not ready" during a gateway flap.
        publishInferenceStatus(inference)
        settleLocalRuntimeNotice(inference)
        setFreeTierRoute(inference.freeTier)
      }
    }

    const refresh = async ({ readiness, force = false }: { readiness: boolean; force?: boolean }) => {
      if (!force && !isViewed()) {
        scheduleRefresh()

        return
      }

      statusReading = true

      try {
        // Wait for every leg before scheduling the next refresh. setInterval
        // allowed a slow runtime check to overlap with later polls, which
        // multiplied load on an already-busy gateway and let stale failures
        // race newer healthy results.
        const [statusResult] = await Promise.allSettled([
          getStatus(),
          // Only the OAuth-success path forces; it is a change signal.
          readiness ? refreshReadiness(force) : Promise.resolve()
        ])

        if (cancelled) {
          return
        }

        // A Webapp tab whose access token expired since its last gated request reads the
        // signed-out body, which omits most of the snapshot: keep the last one.
        if (statusResult.status === 'fulfilled' && !isSignedOutStatus(statusResult.value)) {
          const next = statusResult.value
          statusReadAt = Date.now()
          // Preserve reference identity on a no-op: the 60s tick re-reads a
          // usually-unchanged snapshot, and a fresh object for the same content
          // re-renders every consumer for nothing.
          setStatusSnapshot(previous => (JSON.stringify(previous) === JSON.stringify(next) ? previous : next))
          setMessagingGatewayPlatformsEnabled(hasMessagingGatewayPlatform(next.gateway_platforms))
        }
      } finally {
        statusReading = false
        scheduleRefresh()
      }
    }

    const onReturn = () => {
      if (!isViewed() || cancelled) {
        return
      }

      // Each half answers the return on its own clock; a read in flight (or one
      // younger than RETURN_FRESH_MS) already answers it.
      const now = Date.now()

      if (readinessDue() || now - readinessReadAt >= RETURN_FRESH_MS) {
        void refreshReadiness(true)
      }

      if (statusReading || now - statusReadAt < RETURN_FRESH_MS) {
        return
      }

      if (timer !== undefined) {
        window.clearTimeout(timer)
      }

      void refresh({ readiness: false })
    }

    // `setup.ready` (routed by the gateway-event lifecycle handler for the
    // active source only) says the boot bootstrap just settled the route: one
    // readiness round now, so the chip/strip/onboarding move at once. Rides
    // outside the status tick so it neither resets nor waits on the timer.
    const unsubscribeSetupReady = $setupReadyTick.listen(() => void refreshReadiness(true))
    // Another model may not be local at all: the next tick asks again instead of waiting out the gap.
    const unsubscribeModel = $currentModel.listen(resetLocalBackoff)

    // An OAuth sign-in updates backend readiness, but ambient polling is
    // skipped while the window is unfocused — so a stale credential failure can
    // linger indefinitely if the user stays in the browser after completing the
    // flow. Watch the onboarding store for the auth-success transition and force
    // one readiness refresh that bypasses the focus gate. This does not resume
    // background polling: the forced refresh reschedules the normal (focus-gated)
    // cadence in its `finally`.
    let lastFlowStatus = $desktopOnboarding.get().flow.status

    const unsubscribeOnboarding = $desktopOnboarding.listen(state => {
      const status = state.flow.status
      const becameSuccess = status === 'success' && lastFlowStatus !== 'success'
      lastFlowStatus = status

      if (becameSuccess && !cancelled) {
        if (timer !== undefined) {
          window.clearTimeout(timer)
        }

        void refresh({ readiness: true, force: true })
      }
    })

    document.addEventListener('visibilitychange', onReturn)
    window.addEventListener('focus', onReturn)
    void refresh({ readiness: true })

    return () => {
      cancelled = true
      unsubscribeOnboarding()
      unsubscribeSetupReady()
      unsubscribeModel()
      document.removeEventListener('visibilitychange', onReturn)
      window.removeEventListener('focus', onReturn)

      if (timer !== undefined) {
        window.clearTimeout(timer)
      }
    }
  }, [gatewayScope, gatewayState, requestGateway])

  return { inferenceStatus, statusSnapshot }
}
