import { type GatewayEvent, registryBackendScopeKey } from '@hermes/shared'
import { atom, batch } from 'nanostores'

import type { HermesGateway } from '@/api/client'
import { type ReplayGapEvent, replayGapRecovery } from '@/lib/replay-gap-owner'
import type { SessionResumeResult } from '@/types/hermes'

import { gatewayState } from './gateway-registry-state'
import { isOpen, type Secondary } from './gateway-socket-entry'
import { resetBackgroundPollingGuardAfterRebind } from './session-gone-latch'
import { isSessionRemovalPending } from './session-removal'
import type { SessionOwnerRoute } from './session-request-router'
import type * as SessionStates from './session-states'

const mounted = new Map<string, { count: number }>()
export const $tileReconnectGeneration = atom<ReadonlyMap<string, symbol>>(new Map())

export class TileReconnectSuperseded extends Error {
  constructor() {
    super('Tile reconnect socket was replaced')
  }
}

export function registerMountedSessionTile(storedSessionId: string): () => void {
  const viewer = mounted.get(storedSessionId) ?? { count: 0 }
  viewer.count++
  mounted.set(storedSessionId, viewer)

  return () => {
    if (--viewer.count === 0) {
      mounted.delete(storedSessionId)
      for (const entry of gatewayState().secondaries.values()) {
        entry.tileRebinds?.get(storedSessionId)?.abandonClaim?.()
      }
      const generations = new Map($tileReconnectGeneration.get())
      if (generations.delete(storedSessionId)) {
        $tileReconnectGeneration.set(generations)
      }
    }
  }
}

export interface SecondaryTileRebind {
  generation: symbol
  profile: string
  // The previous binding only relates a replay cursor to this stored id.
  cursorId: string
  snapshotRequired: boolean
  sent?: boolean
  abandonClaim?: () => void
  ownsRoute(): boolean
  eligible(): boolean
  flight?: Promise<{ resumed: SessionResumeResult; authoritativeSnapshot: boolean }>
}

/** Capture durable identities before the background secondary clears its bindings. */
export function secondaryTileRebinds(
  connectionId: string,
  profile: string,
  gateway: HermesGateway,
  getTiles: () => readonly SessionStates.SessionTile[],
  previous?: Map<string, SecondaryTileRebind>
): Map<string, SecondaryTileRebind> {
  const rebinds = new Map<string, SecondaryTileRebind>()
  if (!mounted.size) {
    return rebinds
  }
  const cursors = gateway.getSeqWatermarks()

  for (const { storedSessionId, runtimeId } of getTiles()) {
    const viewer = mounted.get(storedSessionId)
    const unfinished = !runtimeId ? previous?.get(storedSessionId) : undefined
    const cursorId = runtimeId && Object.hasOwn(cursors, runtimeId) ? runtimeId : unfinished?.cursorId

    if (!viewer || !cursorId || (unfinished && !unfinished.eligible())) {
      continue
    }

    const ownsRoute = () => {
      const tile = getTiles().find(candidate => candidate.storedSessionId === storedSessionId)
      const owner = tile?.ownerRoute
      return (
        !isSessionRemovalPending(storedSessionId) &&
        !tile?.error &&
        owner?.connectionId === connectionId &&
        owner.profile === profile &&
        (owner.targetProfile || owner.profile) === profile
      )
    }

    const eligible = () => mounted.get(storedSessionId) === viewer && ownsRoute()
    if (eligible()) {
      rebinds.set(storedSessionId, {
        generation: Symbol(),
        profile,
        cursorId,
        // A gap can consume its cursor before the snapshot arrives. Carry the
        // need for a snapshot, never the discarded socket's flight.
        snapshotRequired: unfinished?.snapshotRequired ?? false,
        eligible,
        ownsRoute
      })
    }
  }

  return rebinds
}

export function publishTileReconnectGeneration(rebinds: Map<string, SecondaryTileRebind>): void {
  if (rebinds.size) {
    const generations = new Map($tileReconnectGeneration.get())
    for (const [id, rebind] of rebinds) {
      generations.set(id, rebind.generation)
    }
    $tileReconnectGeneration.set(generations)
  }
}

export function matchSecondaryTileReplay(
  rebinds: Map<string, SecondaryTileRebind> | undefined,
  cursorId: string,
  profile: string
): SecondaryTileRebind | undefined {
  if (rebinds) {
    for (const rebind of rebinds.values()) {
      if (rebind.cursorId === cursorId && rebind.profile === profile && rebind.eligible()) {
        return rebind
      }
    }
  }
  return undefined
}

// A secondary can reopen on a routed user action as well as on the reconnect
// ladder. Clear its previous socket's bindings before the replacement opens.
export function resetSecondaryTileBindings(
  entry: Secondary,
  ambient: boolean,
  sessionStates: Pick<
    typeof SessionStates,
    '$sessionTiles' | 'resetRouteOwnedTileRuntimeBindings' | 'resetTileRuntimeBindings'
  >
): void {
  const scope = { connectionId: entry.connectionId || 'local', profile: entry.profile }

  // Only the ambient gateway carries un-owned tiles and the main thread. A
  // background route can only mint runtimes for tiles that name it as owner.
  if (ambient) {
    entry.tileRebinds = undefined
    sessionStates.resetTileRuntimeBindings(scope)
  } else {
    if (entry.connectionId) {
      entry.tileRebinds = secondaryTileRebinds(
        entry.connectionId,
        entry.profile,
        entry.gateway,
        () => sessionStates.$sessionTiles.get(),
        entry.tileRebinds
      )
    }
    batch(() => {
      sessionStates.resetRouteOwnedTileRuntimeBindings(scope)
      if (entry.tileRebinds) {
        publishTileReconnectGeneration(entry.tileRebinds)
      }
    })
  }
}

export function markSecondaryTileReplayGap(entry: Secondary, event: GatewayEvent): void {
  const gap = event as ReplayGapEvent
  const recovery = gap[replayGapRecovery]
  const rebinds = entry.tileRebinds
  const tile = recovery && matchSecondaryTileReplay(rebinds, event.session_id ?? '', recovery.profile)
  if (tile && recovery) {
    gap[replayGapRecovery] = {
      ...recovery,
      claimTileRebind: () => {
        if (entry.tileRebinds !== rebinds || !tile.eligible()) {
          return false
        }
        tile.snapshotRequired = true
        tile.abandonClaim = () => {
          tile.abandonClaim = undefined
          // Return the mounted pane's unsent claim to prompt recovery on this exact socket.
          const barrier = entry.gateway.sessionReplayBarrier(tile.cursorId)
          void Promise.resolve(barrier).then(proceed => {
            if (
              proceed !== false &&
              !tile.sent &&
              tile.ownsRoute() &&
              entry.tileRebinds === rebinds &&
              gatewayState().secondaries.get(entry.scope) === entry &&
              isOpen(entry.gateway)
            ) {
              recovery.recoverAttachment?.()
            }
          })
        }
        return true
      }
    }
  }
}

/** Join the already-needed mounted rebind on the socket whose cursor armed it.
 *  Never route this through the generic pool again after awaiting replay. */
export function secondaryTileReconnect(owner: SessionOwnerRoute, storedSessionId: string) {
  const scope = registryBackendScopeKey(owner.connectionId, owner.profile)
  const registry = gatewayState()
  const entry = registry.secondaries.get(scope)
  const rebind = entry?.tileRebinds?.get(storedSessionId)

  if (!entry || !rebind?.eligible()) {
    return undefined
  }

  const assertCurrent = () => {
    if (
      registry.secondaries.get(scope) !== entry ||
      entry.tileRebinds?.get(storedSessionId) !== rebind ||
      !isOpen(entry.gateway) ||
      !rebind.eligible()
    ) {
      throw new TileReconnectSuperseded()
    }
  }

  return {
    assertCurrent,
    resume: () =>
      (rebind.flight ??= (async () => {
        await entry.connectPromise?.catch(() => {
          // A failed dial retires this flight, not the pending snapshot. The
          // next dial publishes a fresh generation even if ambient stays open.
          throw new TileReconnectSuperseded()
        })
        assertCurrent()

        const barrier = entry.gateway.sessionReplayBarrier(rebind.cursorId)
        if (barrier && !(await barrier)) {
          throw new TileReconnectSuperseded()
        }
        assertCurrent()

        const authoritativeSnapshot = rebind.snapshotRequired
        const params = {
          session_id: storedSessionId,
          profile: rebind.profile,
          cols: 96,
          omit_messages: !authoritativeSnapshot
        }
        rebind.sent = true
        const resumed = await entry.gateway
          .request<SessionResumeResult>('session.resume', params)
          .catch((error: unknown) => {
            assertCurrent()
            throw error
          })
        assertCurrent()
        resetBackgroundPollingGuardAfterRebind('session.resume', params, resumed)

        return { authoritativeSnapshot, resumed }
      })())
  }
}

/** Don't hand a settled snapshot to a later reclaim/reopen on this socket. */
export function finishSecondaryTileReconnect(
  owner: SessionOwnerRoute,
  storedSessionId: string,
  generation: symbol
): void {
  const rebinds = gatewayState().secondaries.get(
    registryBackendScopeKey(owner.connectionId, owner.profile)
  )?.tileRebinds
  if (rebinds?.get(storedSessionId)?.generation === generation) {
    rebinds.delete(storedSessionId)
  }
}
