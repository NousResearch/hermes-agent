import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { getApiRequestConnection } from '@/api/client'
import { mutateSessionHttp, resolveListedPinRow } from '@/api/sessions'
import type { SessionInfo } from '@/hermes'
import { hasRegistryTopology } from '@/store/connection-registry-state'
import { captureIaRecorder } from '@/store/ia-metrics'
import { $cronSessions, $messagingSessions, $sessions, sessionPinId } from '@/store/session'
import { $sessionPinWriteIntent } from '@/store/session-pin-sync'
import {
  $removedSessionIds,
  captureSessionTombstoneGenerations,
  sessionRemovalIntersected,
  type SessionTombstoneGenerationSnapshot
} from '@/store/session-removal'

import { sessionRowKey } from './simplified-session-identity'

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

/** The durable identity a pin write is kept under. */
const pinRowKey = (row: SessionInfo) => sessionRowKey(row, sessionPinId(row))

/** Keep acknowledged pins visible while older list requests finish. */
export function useSimplifiedPinWrites(owner: string | null, refresh: () => void | Promise<void>) {
  const retained = useStore($simplifiedPinnedRows)
  const removed = useStore($removedSessionIds)
  const sessions = useStore($sessions)
  const cron = useStore($cronSessions)
  const messaging = useStore($messagingSessions)
  const [writes, setWrites] = useState<ReadonlyMap<string, PinWrite>>(new Map())
  // Keep the clicked stale row and the freshly owner-tagged row on the same optimistic write.
  const resolvedRows = useRef(new WeakMap<SessionInfo, SessionInfo>())
  const resolving = useRef(new Map<string, Set<string>>())
  const [resolvingKeys, setResolvingKeys] = useState<ReadonlySet<string>>(new Set())
  const inflight = useRef(new Set<string>())
  const superseded = useRef(new Set<string>())
  useEffect(
    () =>
      $sessionPinWriteIntent.listen(intent => {
        if (!intent) {
          return
        }

        const key = JSON.stringify([intent.connectionId ?? '', intent.profile, intent.id])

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
      }),
    []
  )

  useEffect(() => {
    const next = new Map(retained)

    for (const row of [...sessions, ...cron, ...messaging]) {
      const key = sessionRowKey(row, sessionPinId(row))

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
        .filter(row => row.connection_id || owner === null),
    [writes, retained, owner, removed]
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
    const record = captureIaRecorder()

    if (!row.connection_id?.trim() && (hasRegistryTopology() || getApiRequestConnection())) {
      const staleKey = pinRowKey(row)

      if (resolving.current.has(staleKey) || inflight.current.has(pinRowKey(resolvedRows.current.get(row) ?? row))) {
        return
      }

      const newerWrites = new Set<string>()
      resolving.current.set(staleKey, newerWrites)
      setResolvingKeys(new Set(resolving.current.keys()))
      const removal = captureSessionTombstoneGenerations()

      const stopIntent = $sessionPinWriteIntent.listen(intent => {
        if (intent) {
          newerWrites.add(JSON.stringify([intent.connectionId ?? '', intent.profile, intent.id]))
        }
      })

      let resolved: SessionInfo

      try {
        resolved = await resolveListedPinRow(row)

        if (!resolved.connection_id?.trim() && getApiRequestConnection() !== null) {
          throw new Error('The gateway changed while confirming the chat owner. Refresh Pinned and try again.')
        }
      } catch (error) {
        record('ia.pin.failed')
        throw error
      } finally {
        stopIntent()
        resolving.current.delete(staleKey)
        setResolvingKeys(new Set(resolving.current.keys()))
      }

      if (newerWrites.has(pinRowKey(resolved)) || pinRowWasRemoved({ row, removal })) {
        return
      }

      resolvedRows.current.set(row, resolved)
      await writePin(resolved, value, record)

      return
    }

    await writePin(row, value, record)
  }

  async function writePin(row: SessionInfo, value: boolean, record: ReturnType<typeof captureIaRecorder>) {
    const key = pinRowKey(row)

    if (inflight.current.has(key)) {
      return
    }

    for (const newerWrites of resolving.current.values()) {
      newerWrites.add(key)
    }

    const stopIntent = $sessionPinWriteIntent.listen(intent => {
      if (intent && JSON.stringify([intent.connectionId ?? '', intent.profile, intent.id]) === key) {
        superseded.current.add(key)
      }
    })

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
          connectionId: row.connection_id?.trim() || undefined,
          profile: row.profile?.trim() || 'default'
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
      inflight.current.delete(key)
    }

    // Hold through late list pages, then let server state win (same 10s window as classic pins).
    if (!superseded.current.has(key)) {
      const retained = new Map($simplifiedPinnedRows.get())

      if (value) {
        retained.set(key, { row: { ...capturedRow, pinned: true }, removal })
      } else {
        retained.delete(key)
      }

      $simplifiedPinnedRows.set(retained)
      setWrites(current =>
        new Map(current).set(key, { row: capturedRow, removal, value, expiresAt: Date.now() + 10_000 })
      )
    }

    await refresh()
  }

  // Stable identities: the sidebar's derived pin list memo keys on these instead of missing every render.
  const value = useCallback(
    (row: SessionInfo) => writes.get(pinRowKey(resolvedRows.current.get(row) ?? row))?.value,
    [writes]
  )

  const pending = useCallback(
    (row: SessionInfo) =>
      resolvingKeys.has(pinRowKey(row)) || writes.get(pinRowKey(resolvedRows.current.get(row) ?? row))?.expiresAt === null,
    [resolvingKeys, writes]
  )

  return { rows, setPinned, value, pending }
}
