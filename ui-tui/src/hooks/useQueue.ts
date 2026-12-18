import { randomUUID } from 'node:crypto'

import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { isServerQueued } from '../app/pendingBubbles.js'
import { captureDestination, type SubmissionDestination } from '../app/submissionDestination.js'
import { $uiState, getUiState, patchUiState } from '../app/uiStore.js'
import { t } from '../i18n/runtime.js'
import {
  isPendingInputUnsaved,
  loadPendingInputs,
  markPendingInputUnsaved,
  pendingDestinationKey,
  pendingInputOwner,
  pendingInputRevision,
  removePendingInput,
  savePendingInput
} from '../lib/pendingInputs.js'
import { rpcErrorMessage } from '../lib/rpc.js'

export interface QueueItem {
  display: string
  text: string
  queued?: boolean
  createdAt?: number
  submissionId?: string
  destination?: SubmissionDestination
  ownerDestination?: SubmissionDestination
  inFlight?: boolean
  failed?: boolean
  attachments?: Array<{ path: string; mime: string }>
  controlMethod?: 'session.steer' | 'session.redirect'
  executionGeneration?: number
  preparedText?: string
  legacyAttempted?: boolean
  settle?: (accepted: boolean) => void
}

export const queueItem = (text: string, display = text): QueueItem => ({ display, text })

export function prependQueueItem(queue: QueueItem[], item: QueueItem): void {
  queue.unshift(item)
}

export function takeQueueItem(queue: QueueItem[], index: number, editedDisplay?: string): QueueItem | undefined {
  if (index < 0 || index >= queue.length) {
    return undefined
  }

  const [item] = queue.splice(index, 1)

  if (!item || editedDisplay === undefined) {
    return item
  }

  const text = editedDisplay.includes(item.display) ? editedDisplay.replace(item.display, item.text) : editedDisplay

  if (text === item.text) {
    return { ...item, display: editedDisplay }
  }

  // New text is a new submission (fresh id, no prior attempt), but the edit keeps what the
  // user queued it with: attachments, destination and the busy-control intent.
  const {
    failed: _f,
    inFlight: _i,
    legacyAttempted: _l,
    preparedText: _p,
    settle: _s,
    submissionId: _id,
    ...kept
  } = item

  return { ...kept, display: editedDisplay, text }
}

// Mutates `arr` in place; returned reference is the same input array, kept
// so callers can chain. Use `Array.prototype.toSpliced` if you need a copy.
export function removeAtInPlace<T>(arr: T[], i: number): T[] {
  if (i < 0 || i >= arr.length) {
    return arr
  }

  arr.splice(i, 1)

  return arr
}

interface PendingQueue {
  revision?: number
  destination?: SubmissionDestination
  edit: number | null
  items: QueueItem[]
}

// Restored and migrated queues order by `createdAt`; one process-wide clock keeps it strictly
// increasing across every session's queue, so two inputs queued in the same millisecond on
// different sessions keep their order when a resume merges them.
let lastCreatedAt = 0

function nextQueueCreatedAt(floor = 0): number {
  lastCreatedAt = Math.max(Date.now(), lastCreatedAt + 1, floor + 1)

  return lastCreatedAt
}

// Rebuild a queue from its records on disk, reusing the in-memory copies. A record missing from
// disk was removed by another client and drops out, unless its id is still unsaved (its save
// failed, so it never had a record): that item stays. A later save or remove clears the id.
// Rows from disk keep the disk's order (another client may have restamped them with /queue
// move); each unsaved row goes before the first record stamped after it.
function rebuildQueue(loaded: QueueItem[], previous: QueueItem[]): QueueItem[] {
  const retained = new Map(previous.map(item => [item.submissionId, item]))
  const items = loaded.map(item => retained.get(item.submissionId) ?? item)
  const onDisk = new Set(items.map(item => item.submissionId))

  const kept = previous
    .filter(item => !onDisk.has(item.submissionId) && isPendingInputUnsaved(item.submissionId))
    .sort((a, b) => (a.createdAt ?? 0) - (b.createdAt ?? 0))

  if (!kept.length) {
    return items
  }

  const merged: QueueItem[] = []
  let next = 0

  items.forEach((item, index) => {
    while (next < kept.length && (kept[next]!.createdAt ?? 0) < (loaded[index]!.createdAt ?? 0)) {
      merged.push(kept[next++]!)
    }

    merged.push(item)
  })

  return [...merged, ...kept.slice(next)]
}

// `gw` owns server-queued rows: the authority's pending fanout is rendered
// after this client's unconfirmed local items, and deleting/editing one goes
// through `prompt.cancel` — the next fanout, not a local splice, retires it.
export function useQueue(gw?: { request: (method: string, params: Record<string, unknown>) => Promise<unknown> }) {
  const ui = useStore($uiState)
  const queues = useRef(new Map<string, PendingQueue>())
  const unbound = useRef<PendingQueue>({ edit: null, items: [] })
  const [, refresh] = useState(0)

  const getQueue = useCallback((destination = captureDestination()) => {
    // Apply compression before resolving a queue, including through stale callbacks.
    for (const [oldKey, source] of queues.current) {
      const owner = pendingInputOwner(source.destination!)
      const newKey = pendingDestinationKey(owner)

      if (newKey === oldKey) {
        continue
      }

      const target = queues.current.get(newKey) ?? { destination: owner, edit: null, items: [] }
      const edited = source.edit === null ? undefined : source.items[source.edit]

      for (const item of source.items) {
        item.ownerDestination = owner

        if (!item.inFlight && !item.failed) {
          item.destination = owner
        }
      }

      target.items = rebuildQueue(loadPendingInputs(owner), [...target.items, ...source.items])

      if (edited) {
        target.edit = target.items.indexOf(edited)
      }

      queues.current.delete(oldKey)
      queues.current.set(newKey, target)
    }

    destination = pendingInputOwner(destination)
    const { sid } = destination

    if (!sid) {
      return unbound.current
    }

    const key = pendingDestinationKey(destination)
    let queue = queues.current.get(key)

    if (!queue) {
      queue = { destination, edit: null, items: loadPendingInputs(destination) }
      queues.current.set(key, queue)
    }

    if (queue.revision !== pendingInputRevision) {
      const edited = queue.edit === null ? undefined : queue.items[queue.edit]
      queue.items = rebuildQueue(loadPendingInputs(destination), queue.items)
      queue.edit = edited ? queue.items.indexOf(edited) : null
      queue.revision = pendingInputRevision
    }

    // Input typed before any session exists belongs to the next attachment,
    // unlike a bound session's queue, which must never migrate on navigation.
    if (unbound.current.items.length) {
      const offset = queue.items.length

      let failure: Error | undefined

      for (const item of unbound.current.items) {
        item.destination = destination
        // Marked before the save: its rename clears the mark, so a later directory sync error
        // does not hold a published row that another client may send and remove.
        markPendingInputUnsaved(item.submissionId)

        try {
          savePendingInput(item)
        } catch (error) {
          failure ??= error as Error
        }

        queue.items.push(item)
      }

      // This can run during render: keep the items in memory and report after it.
      if (failure) {
        const { message } = failure

        queueMicrotask(() => patchUiState({ status: t('canonical.queue.notSavedQueueKept', message) }))
      }

      if (unbound.current.edit !== null) {
        queue.edit = offset + unbound.current.edit
      }

      unbound.current = { edit: null, items: [] }
    }

    return queue
  }, [])

  // Resolve on access, not in an effect: navigation and a drain can happen
  // before React renders again, including through an older input callback.
  const queueRef = useMemo(
    () => ({
      get current() {
        return getQueue().items
      }
    }),
    [getQueue]
  )

  const queueEditRef = useMemo(
    () => ({
      get current() {
        return getQueue().edit
      },
      set current(value: number | null) {
        getQueue().edit = value
      }
    }),
    [getQueue]
  )

  const serverRows = (ui.info?.pending_submissions ?? []).filter(isServerQueued)

  const queuedDisplay = [
    ...queueRef.current.map(item => `${item.failed ? t('canonical.queue.unconfirmedPrefix') : ''}${item.display}`),
    // A queued row reads as main's plain queue line; only an unknown execution keeps its status tag.
    ...serverRows.map(row =>
      row.status === 'queued'
        ? String(row.user)
        : row.status === 'unknown'
          ? t('canonical.queue.lostRow', String(row.user))
          : t('canonical.queue.serverRow', String(row.status), String(row.user))
    )
  ]

  // Indexes past the local items address server rows (read live, not from
  // render state: key handlers run between renders).
  const serverRowAt = useCallback(
    (index: number) => {
      const local = queueRef.current.length

      return index >= local ? (getUiState().info?.pending_submissions ?? []).filter(isServerQueued)[index - local] : undefined
    },
    [queueRef]
  )

  const queueDraft = useCallback(
    (index: number) => serverRowAt(index)?.user ?? queueRef.current[index]?.display ?? '',
    [queueRef, serverRowAt]
  )

  // Resolves once the authority has retired the row; the rejection carries the
  // store's refusal (stale_generation, …) so callers decide what the edited
  // or deleted text becomes.
  const cancelServerRow = useCallback(
    (row: { admission_id: string; status?: string; execution_generation?: number | null }) => {
      const session_id = getUiState().sid
      const unknown = row.status === 'unknown'

      return (gw?.request(unknown ? 'prompt.resolve_unknown' : 'prompt.cancel', {
        session_id, admission_id: row.admission_id,
        ...(unknown ? { execution_generation: row.execution_generation } : {})
      }) ?? Promise.resolve()).catch((error: Error) => {
        if (getUiState().sid === session_id) { patchUiState({ status: t('canonical.queue.discardFailed', rpcErrorMessage(error)) }) }

        throw error
      })
    },
    [gw]
  )

  const queueEditIdx = queueEditRef.current
  const syncQueue = useCallback(() => refresh(version => version + 1), [])

  const setQueueEdit = useCallback(
    (idx: number | null) => {
      queueEditRef.current = idx
      syncQueue()
    },
    [queueEditRef, syncQueue]
  )

  const draft = useCallback(
    (text: string, display: string, destination?: SubmissionDestination, attachments?: QueueItem['attachments']) => {
      const owner = pendingInputOwner(destination ?? captureDestination())
      const queue = getQueue(owner)

      const item: QueueItem = {
        ...queueItem(text, display),
        ...(attachments?.length ? { attachments } : {}),
        submissionId: randomUUID(),
        destination: owner,
        createdAt: nextQueueCreatedAt(queue.items.at(-1)?.createdAt)
      }

      return { queue, item }
    },
    [getQueue]
  )

  const enqueue = useCallback(
    (text: string, display = text, destination?: SubmissionDestination, attachments?: QueueItem['attachments']) => {
      const { queue, item } = draft(text, display, destination, attachments)
      savePendingInput(item)
      queue.items.push(item)
      syncQueue()

      return item
    },
    [draft, syncQueue]
  )

  const prependQ = useCallback(
    (item: QueueItem, destination?: SubmissionDestination) => {
      const queue = getQueue(destination)
      item.inFlight = false
      item.submissionId ??= randomUUID()
      item.destination ??= destination ?? captureDestination()
      savePendingInput(item)

      if (!queue.items.includes(item)) {
        prependQueueItem(queue.items, item)
      }

      syncQueue()
    },
    [getQueue, syncQueue]
  )

  const claim = useCallback(
    (queue: PendingQueue, item: QueueItem) => {
      item.submissionId ??= randomUUID()
      item.destination ??= captureDestination()
      // Journal the attempt first: a failed write must leave the row claimable,
      // not marked in flight with no settle to ever clear it.
      savePendingInput({ ...item, inFlight: true, failed: false })
      item.inFlight = true
      item.failed = false
      let confirmed = false

      item.settle = accepted => {
        if (confirmed) {
          return
        }

        // Resolve migrations while the attempted state still protects the receipt target.
        getQueue()
        confirmed = accepted
        item.inFlight = false
        item.failed = !accepted

        if (accepted) {
          try { removePendingInput(item) } catch (error) {
            patchUiState({ status: t('canonical.queue.journalCleanupFailed', (error as Error).message) })
          }

          for (const pending of queues.current.values()) {
            removeAtInPlace(pending.items, pending.items.indexOf(item))
          }

          removeAtInPlace(queue.items, queue.items.indexOf(item))
        } else {
          savePendingInput(item)
        }

        syncQueue()
      }

      syncQueue()

      return item
    },
    [getQueue, syncQueue]
  )

  useEffect(() => {
    const queue = getQueue()

    for (const receipt of getUiState().info?.pending_submissions ?? []) {
      const item = queue.items.find(
        item =>
          item.submissionId === (receipt.input_id ?? receipt.admission_id) &&
          Boolean(item.destination?.storedSid) &&
          item.destination?.storedSid === receipt.target_session_id &&
          (item.destination?.ownerHome ?? item.destination?.profileHome) === receipt.target_profile_home
      )

      if (!item) {
        continue
      }

      if (item.settle) {
        item.settle(true)
      } else {
        removePendingInput(item)
        removeAtInPlace(queue.items, queue.items.indexOf(item))
        syncQueue()
      }
    }
  }, [ui.info, getQueue, syncQueue])

  // One durable write: the row joins the queue only once its attempt is journaled,
  // so a failed write leaves the composer as the draft's only copy.
  const stage = useCallback(
    (text: string, display = text, destination = captureDestination(), attachments?: QueueItem['attachments']) => {
      const { queue, item } = draft(text, display, destination, attachments)
      item.queued = false
      claim(queue, item)
      queue.items.push(item)
      syncQueue()

      return item
    },
    [draft, claim, syncQueue]
  )

  const dequeue = useCallback(
    (retry = false) => {
      if (getUiState().gatewayConnected === false) { return undefined }
      const queue = getQueue()
      const item = queue.items[0]

      if (!item || item.inFlight || (item.failed && !retry)) {
        return undefined
      }

      try {
        return claim(queue, item)
      } catch (error) {
        patchUiState({ status: t('canonical.queue.notSavedQueueKept', (error as Error).message) })

        return undefined
      }
    },
    [getQueue, claim]
  )

  const takeQ = useCallback(
    (i: number, editedDisplay?: string) => {
      const queue = getQueue()
      const server = serverRowAt(i)

      // Editing a durable row re-admits the edited text as a new input once
      // the authority has retired the original. Until then the edit is a
      // durable local row; a refused retirement leaves it as an unconfirmed
      // draft (Alt+K) instead of admitting a second copy behind the original.
      if (server) {
        if (server.status === 'unknown') {
          patchUiState({ status: t('canonical.queue.unknownExecution') })

          return undefined
        }

        const text = editedDisplay ?? server.user
        const { item } = draft(text, text, queue.destination)
        savePendingInput({ ...item, inFlight: true })
        item.inFlight = true
        queue.items.push(item)
        syncQueue()

        return cancelServerRow(server).then(
          () => claim(queue, item),
          () => {
            item.inFlight = false
            item.failed = true
            savePendingInput(item)
            syncQueue()

            return undefined
          })
      }

      if (queue.items[i]?.inFlight) {
        return undefined
      }

      const previous = queue.items[i]
      const item = takeQueueItem(queue.items, i, editedDisplay)

      if (!item) {
        return undefined
      }

      // New text is a new input. The original's record goes first: a failed removal throws with
      // the row in place and nothing sent. Once its unlink succeeds the original stays in memory,
      // marked unsaved even if the directory sync then fails, until the replacement's claim
      // journals it, so a refused claim loses nothing.
      if (previous && previous.submissionId !== item.submissionId) {
        queue.items.splice(i, 0, previous)
        removePendingInput(previous, true)
        // The replacement's rename clears this mark. If claim throws after it (a directory sync
        // error), the published replacement still takes the original's place, unconfirmed like a
        // cold load, because the composer keeps the draft.
        item.submissionId ??= randomUUID()
        markPendingInputUnsaved(item.submissionId)

        try {
          claim(queue, item)
        } catch (error) {
          if (!isPendingInputUnsaved(item.submissionId)) {
            item.failed = true
            queue.items.splice(queue.items.indexOf(previous), 1, item)
            syncQueue()
          }

          throw error
        }

        queue.items.splice(queue.items.indexOf(previous), 1, item)
        syncQueue()

        return item
      }

      queue.items.splice(i, 0, item)

      return claim(queue, item)
    },
    [getQueue, claim, cancelServerRow, draft, serverRowAt, syncQueue]
  )

  // Hand the queued row's own text to the running turn (`prompt.steer_queued`): the owner consumes the
  // row and steers in one write, so it never also runs as its own turn. False when the owner does not
  // serve it for this row (a local row, an older owner) or refuses it (no running turn): the row stays.
  const steerQ = useCallback(
    (i: number) => {
      const server = serverRowAt(i)

      if (!gw || !server?.controls?.includes('steer')) {
        return Promise.resolve(false)
      }

      return gw
        .request('prompt.steer_queued', { session_id: getUiState().sid, admission_id: server.admission_id })
        .then(() => true, () => false)
    },
    [gw, serverRowAt]
  )

  const removeQ = useCallback(
    (i: number) => {
      const server = serverRowAt(i)

      if (server) {
        return void cancelServerRow(server).catch(() => undefined)
      }

      if (queueRef.current[i]?.inFlight) {
        return
      }

      const item = queueRef.current[i]

      if (item) {
        removePendingInput(item)
      }

      removeAtInPlace(queueRef.current, i)
      syncQueue()
    },
    [queueRef, syncQueue, cancelServerRow, serverRowAt]
  )

  return {
    dequeue,
    stage,
    enqueue,
    prependQ,
    queueDraft,
    queueEditIdx,
    queueEditRef,
    queueRef,
    queuedDisplay,
    removeQ,
    setQueueEdit,
    steerQ,
    takeQ
  }
}
