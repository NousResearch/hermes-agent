import { decideLivenessForceClose, LIVENESS_REPROBE_DELAY_MS, probeGatewayLiveness } from '@hermes/shared'

import { isMissingRpcMethod } from '@/lib/gateway-rpc'
import { errorKind } from '@/lib/identity-trace'
import { gatewayState } from '@/store/gateway-registry-state'
import { clearSecondaryLivenessReprobe, isOpen, type Secondary } from '@/store/gateway-socket-entry'
import { gatewayLiveness } from '@/store/silent-gateways'

const g = gatewayState()
const probing = new WeakSet<object>()

// Scope-local in-flight work for both the forced-wake and stall probes. prompt.submit returns before
// the turn ends (activeRequests 0 mid tool call), so the registry's live-scope hook supplies the turn.
export function secondaryWorkCount(entry: Secondary): number {
  const live = g.config?.liveScopes?.()
  const turnInFlight = live && (live.has(entry.scope) || (!entry.connectionId && live.has(entry.profile))) ? 1 : 0

  return entry.activeRequests + turnInFlight
}

export const secondaryLiveness = (entry: () => Secondary) =>
  gatewayLiveness(
    () => entry().connection,
    () => entry().connectionId
  )

// Probe a live-in-use secondary instead of blind-closing it on a forced wake,
// and close it only when the probe proves it not alive. A half-open TCP
// connection (sleep/wake, silent network drop) reports connectionState
// 'open' forever and fires no close event, so without this close an in-flight
// request rides a dead transport until its per-call timeout — prompt.submit's
// is 30 minutes. Closing arms the entry's ordinary reconnect backoff via its
// onState('closed') handler; a healthy-but-busy backend answers the ping and
// keeps its socket (#94769 review).
export function probeSecondaryLiveness(entry: Secondary): void {
  // A gateway that answers nobody keeps its probe pending: a later wake joins it, not adds a strike.
  if (probing.has(entry.gateway)) {
    return
  }

  probing.add(entry.gateway)

  const probe = probeGatewayLiveness(entry.gateway).finally(() => probing.delete(entry.gateway))

  void probe.then(
    () => {
      entry.livenessProbeFailures = 0
      clearSecondaryLivenessReprobe(entry)
    },
    (error: unknown) => {
      // -32601 (method not found) = a version-skewed but HEALTHY backend that
      // predates the ping method — the same compatibility carve-out the
      // primary's probe makes in use-gateway-boot.
      if (isMissingRpcMethod(error)) {
        entry.livenessProbeFailures = 0
        clearSecondaryLivenessReprobe(entry)

        return
      }

      // The entry may have been pruned or redialed while the probe was
      // pending; only the very same socket may be torn down.
      if (g.secondaries.get(entry.scope) !== entry || !isOpen(entry.gateway)) {
        return
      }

      // ONE missed ping is not proof of death: a live backend mid tool call
      // can starve its event loop past the probe budget, and force-closing it
      // feeds the backend's ws_orphan_reap, interrupting the valid turn
      // (#94769 review). Apply the SAME streak policy as the primary's probe
      // (decideLivenessForceClose): defer the first failure while work is
      // in flight behind a bounded re-probe, close only when the streak is
      // exhausted — or immediately when nothing is in flight to protect.
      entry.livenessProbeFailures += 1

      const decision = decideLivenessForceClose({
        workingSessionCount: secondaryWorkCount(entry),
        consecutiveFailures: entry.livenessProbeFailures
      })

      if (!decision.close) {
        if (entry.livenessReprobeTimer === null) {
          entry.livenessReprobeTimer = setTimeout(() => {
            entry.livenessReprobeTimer = null

            // The entry may have been pruned or redialed while the re-probe
            // waited; only the same open socket may be probed again.
            if (g.secondaries.get(entry.scope) !== entry || !isOpen(entry.gateway)) {
              return
            }

            probeSecondaryLiveness(entry)
          }, LIVENESS_REPROBE_DELAY_MS)
        }

        return
      }

      entry.livenessProbeFailures = 0
      clearSecondaryLivenessReprobe(entry)
      entry.gateway.close(`liveness probe failed: ${errorKind(error)}`)
    }
  )
}
