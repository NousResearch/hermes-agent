import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import type { GatewayRequester } from '@/app/contrib/types'
import {
  $busyInputConfig,
  type BusyInputMode,
  busyInputOwnerKey,
  normalizeBusyInputMode
} from '@/store/busy-input-mode'
import { serverOwnsComposerQueue } from '@/store/composer-queue'
import { $connectionWires } from '@/store/connection-wire'
import { $activeGatewayProfile, $gatewaySwapTarget } from '@/store/profile'
import { $connection, $gatewayState, knownSessionOwner, ownerLookupSessionRows } from '@/store/session'
import { requestForSessionProfile } from '@/store/session-request-router'
import { knownOwnerForSession, sessionTileOwnerRoute } from '@/store/session-states'

function isRuntimeOwnerMismatched(
  sessionId: null | string | undefined,
  connectionId: string | undefined,
  owner: string,
  gatewaySwapTarget: unknown,
  hasRoute: boolean
): boolean {
  const runtimeOwner = sessionId ? knownOwnerForSession(sessionId) : undefined
  const runtimeConnectionId = runtimeOwner && typeof runtimeOwner === 'object' ? runtimeOwner.connectionId : undefined
  const runtimeProfile =
    runtimeOwner && typeof runtimeOwner === 'object'
      ? (runtimeOwner.targetProfile || runtimeOwner.profile)
      : runtimeOwner
  const runtimeOwnerKey = runtimeProfile ? busyInputOwnerKey(runtimeConnectionId ?? connectionId, runtimeProfile) : null

  return Boolean((runtimeOwnerKey && runtimeOwnerKey !== owner) || (gatewaySwapTarget && !hasRoute))
}

export function useBusyInputMode({
  sessionId,
  storedSessionId,
  requestGateway
}: {
  sessionId: string | null
  storedSessionId: string | null
  requestGateway: GatewayRequester
}): BusyInputMode | null {
  const config = useStore($busyInputConfig)
  const connection = useStore($connection)
  const profile = useStore($activeGatewayProfile)
  const gatewayState = useStore($gatewayState)
  const gatewaySwapTarget = useStore($gatewaySwapTarget)
  // A public connection's wire is known only at its gateway.ready; re-read ownership then.
  useStore($connectionWires)

  const route = storedSessionId
    ? (sessionTileOwnerRoute(storedSessionId) ?? knownSessionOwner(ownerLookupSessionRows(), storedSessionId))
    : undefined
  const connectionId = route && typeof route === 'object' ? route.connectionId : connection?.connectionId
  const ownerProfile = route && typeof route === 'object' ? route.profile : route || profile
  const targetProfile = route && typeof route === 'object' ? route.targetProfile : undefined
  const owner = busyInputOwnerKey(connectionId, targetProfile || ownerProfile)
  const ownerMismatch = isRuntimeOwnerMismatched(sessionId, connectionId, owner, gatewaySwapTarget, Boolean(route))

  const [loaded, setLoaded] = useState<{ owner: string; connection: typeof connection; sessionId: string; mode: BusyInputMode } | null>(
    null
  )

  const canonical = serverOwnsComposerQueue(sessionId ?? storedSessionId)
  const configured = !canonical && config?.owner === owner && config.connection === connection ? config.mode : null

  useEffect(() => {
    if (configured !== null || !sessionId || gatewayState !== 'open' || ownerMismatch) {
      return
    }

    let cancelled = false
    const ownerRoute = connectionId ? { connectionId, profile: ownerProfile, targetProfile } : ownerProfile
    let retryTimer: ReturnType<typeof setTimeout> | undefined
    let attempts = 0

    const load = () => {
      attempts += 1
      void requestForSessionProfile<{ value?: unknown }>(ownerRoute, requestGateway, 'config.get', {
        key: 'busy',
        session_id: sessionId
      })
        .then(result => {
          if (!cancelled && result && Object.hasOwn(result, 'value')) {
            setLoaded({ owner, connection, sessionId, mode: normalizeBusyInputMode(result.value) })
          }
        })
        .catch(() => {
          // A failed read must not strand busy Enter on an otherwise healthy socket.
          if (cancelled) {
            return
          }

          if (attempts < 3) {
            retryTimer = setTimeout(load, 1000 * attempts)
          } else {
            // Still unreadable: queue neither interrupts the turn nor drops the words.
            setLoaded({ owner, connection, sessionId, mode: 'queue' })
          }
        })
    }

    load()

    return () => {
      cancelled = true
      clearTimeout(retryTimer)
    }
  }, [
    configured,
    connection,
    connectionId,
    gatewayState,
    owner,
    ownerMismatch,
    ownerProfile,
    requestGateway,
    sessionId,
    targetProfile
  ])

  if (gatewayState !== 'open') {
    return null
  }

  return configured ?? (loaded?.owner === owner && loaded.connection === connection && loaded.sessionId === sessionId ? loaded.mode : null)
}
