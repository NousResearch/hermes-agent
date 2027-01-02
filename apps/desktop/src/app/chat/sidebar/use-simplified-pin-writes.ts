import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import type { ProfileScope } from '@/api/client'
import { mutateSessionHttp } from '@/api/sessions'
import type { SessionInfo } from '@/hermes'
import { captureIaRecorder } from '@/store/ia-metrics'
import { placePinnedChat } from '@/store/pinned-order'
import { $cronSessions, $messagingSessions, $sessions, sessionPinId } from '@/store/session'
import { $sessionPinWriteIntent, capturePinEdits, settleRemotePinWrite } from '@/store/session-pin-sync'
import {
  $removedSessionIds,
  captureSessionTombstoneGenerations,
  sessionRemovalIntersected,
  type SessionTombstoneGenerationSnapshot
} from '@/store/session-removal'

import { isSessionMutationSuperseded } from '../../../../../shared/src/session-http-mutations'

import { sessionOwnerKey, useAmbientOwnerConnectionId } from './simplified-session-identity'

// A successful remote pin must outlive the search and the sidebar mount that discovered it.
interface CachedPin {
  row: SessionInfo
  removal: SessionTombstoneGenerationSnapshot
}
export const $simplifiedPinnedRows = atom<ReadonlyMap<string, CachedPin>>(new Map())

type PinWrite = CachedPin & { value: boolean; expiresAt: number | null }

function pinRowWasRemoved(pin: CachedPin) {
  return (
    sessionRemovalIntersected(pin.removal, pin.row.id) || sessionRemovalIntersected(pin.removal, sessionPinId(pin.row))
  )
}

/** The durable identity a pin write is kept under. The third argument pins the fold to `local`: an
 *  untagged row is a local row, never "whichever gateway the window currently requests through". With
 *  the ambient default, activating a kept remote gateway turned every untagged local row's key into
 *  that gateway's, so the local copy collided with its same-id remote twin (and a later gateway
 *  switch stranded an entry under the old key). */
const pinRowKey = (row: SessionInfo, installIdOf?: (connectionId: string) => string | undefined) =>
  sessionOwnerKey(row, sessionPinId(row), 'local', installIdOf)

/** The write key a shared pin intent names, normalized exactly like the rows it must supersede. A
 *  non-sidebar unpin stamps `connectionId: 'local'` from `ambientOwnerConnectionId()`, while the
 *  sidebar's bare local row serializes as `""`; both fold to `local` here, so the newer intent
 *  matches the in-flight write and the retained row. */
const pinIntentKey = (
  intent: { id: string; profile: string; connectionId: string | null },
  installIdOf?: (connectionId: string) => string | undefined
) =>
  sessionOwnerKey(
    { connection_id: intent.connectionId ?? undefined, id: intent.id, profile: intent.profile },
    intent.id,
    'local',
    installIdOf
  )

const pinScopeForRow = (row: { connection_id?: null | string; profile?: null | string }): ProfileScope => {
  const profile = row.profile || 'default'
  const connectionId = String(row.connection_id ?? '').trim()

  // A tagged row names its own machine; keep the exact route it carried.
  if (connectionId) {
    return { connectionId, profile }
  }

  // An untagged row is the window's PRIMARY row. Freeze the route the list
  // resolved it under before the write leaves: with `pinnedRoute` the shared
  // owner resolver can neither substitute a same-ID remote tile's route nor
  // follow the ambient scope. A null route keeps the v1 target (this machine
  // or its per-profile remote override) exactly as the unpinned list fetched
  // it, which matters because an explicit `local` bypasses Electron's legacy
  // per-profile remote override, and a remote registry tag would misroute the
  // row to a machine that never had it (HADESK-1258).
  return { connectionId: null, pinnedRoute: true, profile }
}

/** Keep acknowledged pins visible while older list requests finish. `installIdOf` folds two
 *  connections that reach one gateway, so a pin written through either clears the same chat. */
export function useSimplifiedPinWrites(
  owner: string | null,
  refresh: () => void | Promise<void>,
  installIdOf?: (connectionId: string) => string | undefined
) {
  // The roster can resolve `installIdOf` while a PATCH is out: the settle must read the fold that
  // exists then, not the one the write started under, or the ssh route's unpin never reaches the
  // local copy of the same chat. Reads through the ref also keep the key callbacks stable.
  const installIdOfRef = useRef(installIdOf)
  installIdOfRef.current = installIdOf
  const rowKey = useCallback((row: SessionInfo) => pinRowKey(row, installIdOfRef.current), [])
  const intentKey = useCallback(
    (intent: { id: string; profile: string; connectionId: string | null }) =>
      pinIntentKey(intent, installIdOfRef.current),
    []
  )
  /** Everything held for this chat under either of its identities. `installIdOf` resolves only
   *  after the fleet roster loads, so a search-only pin kept as `connection:<conn>` must still be
   *  found (and migrated) once the same machine folds to `install:<installId>`. Leaving the stale
   *  key behind duplicated the write and let the old entry resurrect a pin the user had removed. */
  const heldKeys = useCallback(
    (entries: ReadonlyMap<string, CachedPin>, key: string) =>
      [...entries]
        .filter(([storedKey, entry]) => storedKey === key || rowKey(entry.row) === key)
        .map(([storedKey]) => storedKey),
    [rowKey]
  )
  const retained = useStore($simplifiedPinnedRows)
  const removed = useStore($removedSessionIds)
  const sessions = useStore($sessions)
  const cron = useStore($cronSessions)
  const messaging = useStore($messagingSessions)
  // The retention filter below reads the ambient owner; subscribing keys its memo on that scope,
  // so a connection switch re-filters a search-only pin instead of holding the old machine's row.
  const requestConnection = useAmbientOwnerConnectionId()
  const [writes, setWrites] = useState<ReadonlyMap<string, PinWrite>>(new Map())
  // Key -> the row it was started for: `installIdOf` can resolve mid-write, so an in-flight write
  // must still be found by the fold of its row, not only by the key it started under.
  const inflight = useRef(new Map<string, SessionInfo>())
  const superseded = useRef(new Set<string>())
  // Newer intent for a chat wins: an in-flight write to it is superseded, and its held row and optimistic value go.
  const supersede = useCallback(
    (key: string) => {
      for (const [inflightKey, inflightRow] of inflight.current) {
        if (inflightKey === key || rowKey(inflightRow) === key) {
          superseded.current.add(inflightKey)
        }
      }

      const retained = new Map($simplifiedPinnedRows.get())
      const staleRetained = heldKeys(retained, key)

      if (staleRetained.length) {
        for (const staleKey of staleRetained) {
          retained.delete(staleKey)
        }
        $simplifiedPinnedRows.set(retained)
      }

      setWrites(current => {
        const staleKeys = heldKeys(current, key)

        if (!staleKeys.length) {
          return current
        }

        const next = new Map(current)
        for (const staleKey of staleKeys) {
          next.delete(staleKey)
        }

        return next
      })
    },
    [heldKeys, rowKey]
  )
  useEffect(
    () =>
      $sessionPinWriteIntent.listen(intent => {
        if (intent) {
          supersede(intentKey(intent))
        }
      }),
    [intentKey, supersede]
  )

  useEffect(() => {
    const next = new Map(retained)
    const dead = new Set<string>()

    for (const row of [...sessions, ...cron, ...messaging]) {
      if (row.pinned !== false && !row.hidden && !row.archived) {
        continue
      }

      const key = rowKey(row)

      // A write still holds this chat under either identity; the guard owns it until it settles.
      if (heldKeys(writes, key).length) {
        continue
      }

      for (const staleKey of heldKeys(next, key)) {
        dead.add(staleKey)
      }
    }

    for (const deadKey of dead) {
      next.delete(deadKey)
    }

    if (next.size !== retained.size) {
      $simplifiedPinnedRows.set(next)
    }
  }, [sessions, cron, messaging, writes, retained, rowKey, heldKeys, installIdOf])

  const rows = useMemo(
    () =>
      [...retained.values(), ...writes.values()]
        .filter(pin => !removed.has(pin.row.id) && !pinRowWasRemoved(pin))
        .map(pin => pin.row)
        .filter(row => {
          if (row.connection_id || owner === null) {
            return true
          }

          // An untagged row is this machine while the window's ambient request is local (or bare):
          // keep the search-only local hit in Pinned instead of dropping it when the search clears
          // (HADESK-608). A non-local request connection means the bare row answers that remote
          // backend, not this one, so it stays out.
          return owner === 'local' && (!requestConnection || requestConnection === 'local')
        }),
    [writes, retained, owner, removed, requestConnection]
  )

  useEffect(() => {
    const now = Date.now()
    const next = new Map(writes)
    let delay = Infinity

    for (const [key, write] of writes) {
      if (write.expiresAt === null) {
        continue
      }

      if (write.expiresAt <= now) {
        next.delete(key)
      } else {
        delay = Math.min(delay, write.expiresAt - now)
      }
    }

    if (next.size !== writes.size) {
      setWrites(next)

      return
    }

    if (Number.isFinite(delay)) {
      const timer = window.setTimeout(() => setWrites(current => new Map(current)), delay)

      return () => window.clearTimeout(timer)
    }
  }, [writes])

  async function setPinned(row: SessionInfo, value: boolean) {
    const key = rowKey(row)
    const previousKeys = heldKeys(writes, key)

    // The same chat may still be held under its pre-roster identity (`connection:<conn>`); treat it
    // as the same in-flight write instead of duplicating the PATCH under the folded key.
    const sameWriteOut =
      [...inflight.current].some(([inflightKey, inflightRow]) => inflightKey === key || rowKey(inflightRow) === key) ||
      previousKeys.some(staleKey => inflight.current.has(staleKey))

    if (sameWriteOut) {
      return
    }

    const liveInstallIdOf = (connectionId: string) => installIdOfRef.current?.(connectionId)
    const latestRowKey = (target: SessionInfo) =>
      sessionOwnerKey(target, sessionPinId(target), 'local', installIdOfRef.current)
    const latestIntentKey = (intent: { id: string; profile: string; connectionId: string | null }) =>
      sessionOwnerKey(
        { connection_id: intent.connectionId ?? undefined, id: intent.id, profile: intent.profile },
        intent.id,
        'local',
        installIdOfRef.current
      )
    const matchingKeys = <T extends { row: SessionInfo }>(
      map: ReadonlyMap<string, T>,
      currentKey: string
    ): string[] => {
      const matches: string[] = []

      for (const [storedKey, entry] of map) {
        if (storedKey === key || storedKey === currentKey || latestRowKey(entry.row) === currentKey) {
          matches.push(storedKey)
        }
      }

      return matches
    }
    const capturedRow = row
    const stopIntent = $sessionPinWriteIntent.listen(intent => {
      if (intent && (latestIntentKey(intent) === latestRowKey(capturedRow) || intentKey(intent) === key)) {
        superseded.current.add(key)
      }
    })
    // A pin or unpin of this chat made elsewhere in the app while the write is out is newer intent too. It
    // may publish no write intent (an unloaded row waits as pending), or name the owner differently.
    const edits = capturePinEdits(row, liveInstallIdOf)

    if (value) {
      placePinnedChat(sessionPinId(row), undefined, [row.id, ...(row._lineage_ids ?? [])])
    }

    const record = captureIaRecorder()
    const previous = previousKeys
      .map(staleKey => writes.get(staleKey))
      .find((write): write is PinWrite => write !== undefined)
    const removal = captureSessionTombstoneGenerations()
    superseded.current.delete(key)
    inflight.current.set(key, capturedRow)
    setWrites(current => {
      const next = new Map(current)
      for (const staleKey of heldKeys(next, key)) {
        next.delete(staleKey)
      }
      return next.set(key, { row: capturedRow, removal, value, expiresAt: null })
    })

    try {
      // A stale-precondition retry re-reads the fence, so it must not replay this toggle once a
      // newer Pin or Unpin of the chat is the user's latest word: another window's Pin can commit
      // before this older Unpin reaches the server, and a replay would flip it back to `false`. It
      // must not replay over an Archive either — the removal already owns the durable write.
      await mutateSessionHttp(
        row.id,
        'PATCH',
        { pinned: value },
        pinScopeForRow(row),
        undefined,
        undefined,
        undefined,
        {
          shouldRetry: () =>
            !superseded.current.has(key) && !edits.superseded() && !pinRowWasRemoved({ removal, row: capturedRow })
        }
      )
      record(value ? 'ia.pin.pinned' : 'ia.pin.unpinned')
    } catch (error) {
      if (isSessionMutationSuperseded(error)) {
        // A newer edit owns the chat and nothing was written; `finally` retires this write. The
        // overlay goes with it, or the cancelled pin leaves the chat looking pinned again.
        supersede(latestRowKey(capturedRow))
        return
      }
      record('ia.pin.failed')
      setWrites(current => {
        if (superseded.current.has(key)) {
          return current
        }

        const currentKey = latestRowKey(capturedRow)
        const next = new Map(current)
        for (const staleKey of matchingKeys(next, currentKey)) {
          next.delete(staleKey)
        }

        if (previous && (previous.expiresAt === null || previous.expiresAt > Date.now())) {
          next.set(currentKey, previous)
        }

        return next
      })
      throw error
    } finally {
      stopIntent()

      if (edits.superseded()) {
        superseded.current.add(key)
        supersede(latestRowKey(capturedRow))
      }

      inflight.current.delete(key)
    }

    // Hold through late list pages, then let server state win (same 10s window as classic pins).
    if (!superseded.current.has(key)) {
      const currentKey = latestRowKey(capturedRow)
      const retained = new Map($simplifiedPinnedRows.get())

      // A copy kept under the pre-roster identity must not outlive this settle: it would resurrect
      // the old value once the 10 s guard lapses.
      for (const staleKey of matchingKeys(retained, currentKey)) {
        retained.delete(staleKey)
      }

      if (value) {
        retained.set(currentKey, { row: { ...capturedRow, pinned: true }, removal })
      }

      // The local pin set follows, or a stale id there re-pins an older chat when it next loads.
      settleRemotePinWrite(capturedRow, value, edits, installIdOfRef.current)

      $simplifiedPinnedRows.set(retained)
      setWrites(current => {
        const next = new Map(current)
        for (const staleKey of matchingKeys(next, currentKey)) {
          next.delete(staleKey)
        }
        return next.set(currentKey, { row: capturedRow, removal, value, expiresAt: Date.now() + 10_000 })
      })
    }
    await refresh()
  }

  // Stable identities: the sidebar's derived pin list memo keys on these instead of missing every render.
  // Looking through the fold keeps a guard written before the roster resolved visible after it does.
  const write = useCallback(
    (row: SessionInfo) =>
      heldKeys(writes, rowKey(row))
        .map(storedKey => writes.get(storedKey))
        .find((entry): entry is PinWrite => entry !== undefined),
    [heldKeys, rowKey, writes]
  )
  const value = useCallback((row: SessionInfo) => write(row)?.value, [write])
  const pending = useCallback((row: SessionInfo) => write(row)?.expiresAt === null, [write])

  return { rows, setPinned, value, pending }
}
