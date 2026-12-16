import { atom, batch } from 'nanostores'

import { type ReplayGapEvent, replayGapRecovery } from '@/lib/replay-gap-owner'
import type { SessionResumeResult } from '@/types/hermes'

import { gatewayState } from './gateway-registry-state'
import { isOpen, type Secondary } from './gateway-socket-entry'
import { resetBackgroundPollingGuardAfterRebind } from './session-gone-latch'
import { isSessionRemovalPending } from './session-removal'
import type * as SessionStates from './session-states'

// A parked tile is still in $sessionTiles. Only a mounted pane can promise
// to send a resume. Each new dial replaces the flight, even on a failed dial.
const mounted = new Map<string, number>()
export const $tileRebinds = atom<ReadonlyMap<string, TileRebind>>(new Map())

export class TileReconnectSuperseded extends Error {}

export function registerMountedSessionTile(id: string) {
  mounted.set(id, (mounted.get(id) ?? 0) + 1)
  return () => {
    const count = mounted.get(id)!
    if (count > 1) {
      mounted.set(id, count - 1)
      return
    }
    mounted.delete(id)
    $tileRebinds.get().get(id)?.finish(true)
  }
}

function ownsTile(entry: Secondary, tile?: SessionStates.SessionTile) {
  const route = tile?.ownerRoute
  return (
    route &&
    route.connectionId === entry.connectionId &&
    route.profile === entry.profile &&
    (!route.targetProfile || route.targetProfile === entry.profile) &&
    !tile.error &&
    !isSessionRemovalPending(tile.storedSessionId)
  )
}

export function resetSecondaryTiles(entry: Secondary, states: typeof SessionStates, ambient: boolean) {
  const scope = { connectionId: entry.connectionId || 'local', profile: entry.profile }
  batch(() => {
    if (mounted.size) {
      captureTileRebinds(entry, states.$sessionTiles, ambient)
    }
    if (ambient) {
      states.resetTileRuntimeBindings(scope)
    } else {
      states.resetRouteOwnedTileRuntimeBindings(scope)
    }
  })
}

/** Capture before the route reset. A gap may consume the replay cursor before
 * the snapshot arrives: carry that obligation, not the old socket's promise. */
function captureTileRebinds(entry: Secondary, tiles: typeof SessionStates.$sessionTiles, ambient: boolean) {
  const current = $tileRebinds.get()
  const next = new Map(current)
  const cursors = entry.gateway.getSeqWatermarks()
  for (const id of mounted.keys()) {
    const previous = next.get(id)
    const tile = tiles.get().find(candidate => candidate.storedSessionId === id)
    const unfinished = previous?.entry.scope === entry.scope && !tile?.runtimeId ? previous : undefined
    if (previous?.entry.scope === entry.scope) {
      next.delete(id)
    }
    if (ambient || !ownsTile(entry, tile)) {
      continue
    }
    const cursor = tile?.runtimeId ?? unfinished?.cursor
    if (cursor && (unfinished || Object.hasOwn(cursors, cursor))) {
      next.set(id, new TileRebind(entry, id, cursor, tiles, unfinished?.snapshot ?? false))
    }
  }
  if (current.size !== next.size || [...next].some(([id, tile]) => current.get(id) !== tile)) {
    $tileRebinds.set(next)
  }
}

function matchTileReplay(entry: Secondary, cursor: string, profile: string) {
  for (const tile of $tileRebinds.get().values()) {
    if (tile.entry === entry && entry.profile === profile && tile.cursor === cursor && tile.ownsRoute()) {
      return tile
    }
  }
  return undefined
}

export function resumeReplayedTile(entry: Secondary, cursor: string, profile: string): boolean {
  const tile = matchTileReplay(entry, cursor, profile)
  if (!tile) {
    return false
  }
  // Successful replay still needs attachment. Start or join the pane's
  // flight even if ambient readiness delays its effect. The pane consumes
  // the same result (including errors) when ready.
  void tile.resume().catch(() => undefined)
  return true
}

export function markSecondaryTileReplayGap(entry: Secondary, event: ReplayGapEvent) {
  const recovery = event[replayGapRecovery]
  if (recovery) {
    const tile = matchTileReplay(entry, event.session_id ?? '', recovery.profile)
    if (tile) {
      recovery.claimTileRebind = () => {
        if (!tile.current()) {
          return false
        }
        tile.snapshot = true
        tile.release = recovery.recoverAttachment
        return true
      }
    }
  }
}

class TileRebind {
  flight?: Promise<SessionResumeResult>
  release?: () => void

  constructor(
    readonly entry: Secondary,
    readonly id: string,
    readonly cursor: string,
    readonly tiles: typeof SessionStates.$sessionTiles,
    public snapshot: boolean
  ) {}

  ownsRoute() {
    return (
      gatewayState().secondaries.get(this.entry.scope) === this.entry &&
      ownsTile(
        this.entry,
        this.tiles.get().find(tile => tile.storedSessionId === this.id)
      )
    )
  }

  current() {
    return $tileRebinds.get().get(this.id) === this && this.ownsRoute() && isOpen(this.entry.gateway)
  }

  assertCurrent() {
    if (!this.current()) {
      throw new TileReconnectSuperseded()
    }
  }

  finish(parked = false) {
    if ($tileRebinds.get().get(this.id) !== this) {
      return
    }
    const next = new Map($tileRebinds.get())
    next.delete(this.id)
    $tileRebinds.set(next)
    if (parked && this.release && this.ownsRoute() && isOpen(this.entry.gateway)) {
      // The socket's own replay barrier rejects a discarded generation.
      const barrier = this.entry.gateway.sessionReplayBarrier(this.cursor)
      void Promise.resolve(barrier).then(proceed => {
        if (proceed !== false && this.ownsRoute() && isOpen(this.entry.gateway)) {
          this.release?.()
        }
      })
    }
  }

  resume() {
    return (this.flight ??= this.send())
  }

  private async send() {
    const { gateway, profile } = this.entry
    await this.entry.connectPromise?.catch(() => {
      throw new TileReconnectSuperseded()
    })
    this.assertCurrent()
    if ((await gateway.sessionReplayBarrier(this.cursor)) === false) {
      throw new TileReconnectSuperseded()
    }
    this.assertCurrent()
    const params = { session_id: this.id, profile, cols: 96, omit_messages: !this.snapshot }
    this.release = undefined
    const resumed = await gateway
      .request<SessionResumeResult>('session.resume', params)
      .finally(() => this.assertCurrent())
    resetBackgroundPollingGuardAfterRebind('session.resume', params, resumed)
    return resumed
  }
}
