import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { mutateSessionHttp } from '@/api/sessions'
import type { SessionInfo } from '@/hermes'
import { captureIaRecorder } from '@/store/ia-metrics'
import {
  $cronSessions,
  $messagingSessions,
  $sessions,
  sessionPinId,
  setCronSessions,
  setMessagingSessions,
  setSessions
} from '@/store/session'
import { $sessionPinWriteIntent, capturePinEdits, settleRemotePinWrite } from '@/store/session-pin-sync'
import {
  $removedSessionIds,
  captureSessionTombstoneGenerations,
  sessionRemovalIntersected,
  type SessionTombstoneGenerationSnapshot
} from '@/store/session-removal'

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
const pinRowKey = (row: SessionInfo) => sessionOwnerKey(row, sessionPinId(row), 'local')

/** The write key a shared pin intent names, normalized exactly like the rows it must supersede. A
 *  non-sidebar unpin stamps `connectionId: 'local'` from `ambientOwnerConnectionId()`, while the
 *  sidebar's bare local row serializes as `""`; both fold to `local` here, so the newer intent
 *  matches the in-flight write and the retained row. */
const pinIntentKey = (intent: { id: string; profile: string; connectionId: string | null }) =>
  sessionOwnerKey(
    { connection_id: intent.connectionId ?? undefined, id: intent.id, profile: intent.profile },
    intent.id,
    'local'
  )

/** Update `pinned` in place across every loaded sidebar slice matching `row`'s durable owner key,
 *  leaving untouched row references intact. Returns true when at least one loaded slice held the
 *  row (so callers can skip a full sidebar list reload after an acknowledged PATCH). */
function patchPinnedInSlices(row: SessionInfo, pinned: boolean): boolean {
  const key = pinRowKey(row)
  let found = false
  const patch = (rows: SessionInfo[]) => {
    const index = rows.findIndex(r => pinRowKey(r) === key)

    if (index < 0) {
      return rows
    }

    found = true

    return rows[index].pinned === pinned ? rows : rows.with(index, { ...rows[index], pinned })
  }

  setSessions(patch)
  setMessagingSessions(patch)
  setCronSessions(patch)

  return found
}

/** Keep acknowledged pins visible while older list requests finish. */
export function useSimplifiedPinWrites(owner: string | null, refresh: () => void | Promise<void>) {
  const retained = useStore($simplifiedPinnedRows)
  const removed = useStore($removedSessionIds)
  const sessions = useStore($sessions)
  const cron = useStore($cronSessions)
  const messaging = useStore($messagingSessions)
  // The retention filter below reads the ambient owner; subscribing keys its memo on that scope,
  // so a connection switch re-filters a search-only pin instead of holding the old machine's row.
  const requestConnection = useAmbientOwnerConnectionId()
  const [writes, setWrites] = useState<ReadonlyMap<string, PinWrite>>(new Map())
  const inflight = useRef(new Set<string>())
  const superseded = useRef(new Set<string>())
  // Newer intent for a chat wins: an in-flight write to it is superseded, and its held row and optimistic value go.
  const supersede = useCallback((key: string) => {
    if (inflight.current.has(key)) {
      superseded.current.add(key)
    }

    const retained = new Map($simplifiedPinnedRows.get())
    retained.delete(key)
    $simplifiedPinnedRows.set(retained)
    setWrites(current => {
      if (!current.has(key)) {
        return current
      }

      const next = new Map(current)
      next.delete(key)

      return next
    })
  }, [])
  useEffect(
    () =>
      $sessionPinWriteIntent.listen(intent => {
        if (intent) {
          supersede(pinIntentKey(intent))
        }
      }),
    [supersede]
  )

  useEffect(() => {
    const next = new Map(retained)

    for (const row of [...sessions, ...cron, ...messaging]) {
      const key = pinRowKey(row)

      if (!writes.has(key) && (row.pinned === false || row.hidden || row.archived)) {
        next.delete(key)
      }
    }

    if (next.size !== retained.size) {
      $simplifiedPinnedRows.set(next)
    }
  }, [sessions, cron, messaging, writes, retained])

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
    const key = pinRowKey(row)

    if (inflight.current.has(key)) {
      return
    }

    const stopIntent = $sessionPinWriteIntent.listen(intent => {
      if (intent && pinIntentKey(intent) === key) {
        superseded.current.add(key)
      }
    })
    // A pin or unpin of this chat made elsewhere in the app while the write is out is newer intent too. It
    // may publish no write intent (an unloaded row waits as pending), or name the owner differently.
    const edits = capturePinEdits(row)

    const record = captureIaRecorder()
    const previous = writes.get(key)
    const capturedRow = row
    const removal = captureSessionTombstoneGenerations()
    superseded.current.delete(key)
    inflight.current.add(key)
    setWrites(current => new Map(current).set(key, { row: capturedRow, removal, value, expiresAt: null }))

    try {
      await mutateSessionHttp(
        row.id,
        'PATCH',
        { pinned: value },
        {
          connectionId: row.connection_id || undefined,
          profile: row.profile || 'default'
        }
      )
      record(value ? 'ia.pin.pinned' : 'ia.pin.unpinned')
    } catch (error) {
      record('ia.pin.failed')
      setWrites(current => {
        if (superseded.current.has(key)) {
          return current
        }

        const next = new Map(current)

        if (previous && (previous.expiresAt === null || previous.expiresAt > Date.now())) {
          next.set(key, previous)
        } else {
          next.delete(key)
        }

        return next
      })
      throw error
    } finally {
      stopIntent()

      if (edits.superseded()) {
        supersede(key)
      }

      inflight.current.delete(key)
    }

    // Hold through late list pages, then let server state win (same 10s window as classic pins).
    let patchedInPlace = false

    if (!superseded.current.has(key)) {
      const retained = new Map($simplifiedPinnedRows.get())

      if (value) {
        retained.set(key, { row: { ...capturedRow, pinned: true }, removal })
      } else {
        retained.delete(key)
      }

      // The local pin set follows, or a stale id there re-pins an older chat when it next loads.
      settleRemotePinWrite(capturedRow, value, edits)
      patchedInPlace = patchPinnedInSlices(capturedRow, value)

      $simplifiedPinnedRows.set(retained)
      setWrites(current =>
        new Map(current).set(key, { row: capturedRow, removal, value, expiresAt: Date.now() + 10_000 })
      )
    }

    // Only reload the full sidebar when the write was superseded or touched an off-page row
    // absent from every loaded slice (e.g. a search hit). Loaded rows are already updated in
    // place above and survive past the 10 s write-guard window even if sessions.changed lags.
    if (!patchedInPlace) {
      await refresh()
    }
  }

  // Stable identities: the sidebar's derived pin list memo keys on these instead of missing every render.
  const value = useCallback((row: SessionInfo) => writes.get(pinRowKey(row))?.value, [writes])
  const pending = useCallback((row: SessionInfo) => writes.get(pinRowKey(row))?.expiresAt === null, [writes])

  return { rows, setPinned, value, pending }
}
