// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as HoldsModule from './composer-queue-edit-holds'
import {
  $queuedPromptEditHolds,
  acquireQueuedPromptEditHold,
  clearQueuedEntrySubmitting,
  drainableQueueHead,
  isQueuedEntrySubmitting,
  markQueuedEntrySubmitting,
  QUEUE_EDIT_HOLD_HEARTBEAT_MS,
  QUEUE_EDIT_HOLD_KEY_PREFIX,
  QUEUE_EDIT_HOLD_TTL_MS,
  queuedPromptEditHeld,
  queuedPromptEditHoldStorageKey,
  releaseQueuedPromptEditHold,
  resetQueuedPromptEditHoldsForTests
} from './composer-queue-edit-holds'

type Holds = typeof HoldsModule

const storedLease = (entryId: string): undefined | { expiresAt: number; ownerId: string } => {
  const raw = window.localStorage.getItem(queuedPromptEditHoldStorageKey(entryId))

  return raw ? JSON.parse(raw) : undefined
}

/** What the browser does after one window writes: every other window hears about that key. */
const announce = (entryId: string) =>
  window.dispatchEvent(new StorageEvent('storage', { key: queuedPromptEditHoldStorageKey(entryId) }))

/** A lease another window wrote, with no module of ours behind it. */
function leaseFromAnotherWindow(entryId: string, expiresAt: number, ownerId = 'other-window') {
  window.localStorage.setItem(queuedPromptEditHoldStorageKey(entryId), JSON.stringify({ expiresAt, ownerId }))
  announce(entryId)
}

/** A second window: its own copy of the module (its own memory), the same localStorage. */
async function openAnotherWindow(): Promise<Holds> {
  vi.resetModules()

  return import('./composer-queue-edit-holds')
}

describe('queued prompt edit holds', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    window.localStorage.clear()
    resetQueuedPromptEditHoldsForTests()
  })

  afterEach(() => {
    resetQueuedPromptEditHoldsForTests()
    window.localStorage.clear()
    vi.useRealTimers()
  })

  it('holds one row for one owner, and says so to every reader', () => {
    expect(acquireQueuedPromptEditHold('a', 'editor-1')).toBe(true)

    expect(queuedPromptEditHeld('a')).toBe(true)
    expect(queuedPromptEditHeld('a', 'editor-1')).toBe(false)
    expect(queuedPromptEditHeld('b')).toBe(false)
    expect($queuedPromptEditHolds.get()).toEqual({ a: 'editor-1' })
    // A second editor cannot take the row; the first can ask again.
    expect(acquireQueuedPromptEditHold('a', 'editor-2')).toBe(false)
    expect(acquireQueuedPromptEditHold('a', 'editor-1')).toBe(true)
  })

  it('releases only for the owner, and publishes the release', () => {
    acquireQueuedPromptEditHold('a', 'editor-1')
    const seen = vi.fn()
    const stop = $queuedPromptEditHolds.listen(seen)

    releaseQueuedPromptEditHold('a', 'editor-2')
    expect(queuedPromptEditHeld('a')).toBe(true)
    expect(seen).not.toHaveBeenCalled()

    releaseQueuedPromptEditHold('a', 'editor-1')
    expect(queuedPromptEditHeld('a')).toBe(false)
    expect(seen).toHaveBeenCalledTimes(1)
    expect($queuedPromptEditHolds.get()).toEqual({})
    expect(storedLease('a')).toBeUndefined()
    stop()
  })

  it('a held head holds the queue; a held later row does not', () => {
    const queue = [{ id: 'srv', serverStatus: 'queued' }, { id: 'a' }, { id: 'b' }]

    expect(drainableQueueHead(queue)?.id).toBe('a')
    acquireQueuedPromptEditHold('b', 'editor-1')
    expect(drainableQueueHead(queue)?.id).toBe('a')
    acquireQueuedPromptEditHold('a', 'editor-2')
    expect(drainableQueueHead(queue)).toBeUndefined()
  })

  // Review 1: every lease has its own storage key, so editors on different rows never write the
  // same record, and every write and delete is checked against the record's owner.
  describe('two windows', () => {
    it('keep both leases when they edit different rows, and releasing one never drops the other', async () => {
      const other = await openAnotherWindow()

      expect(acquireQueuedPromptEditHold('a', 'editor-1')).toBe(true)
      expect(other.acquireQueuedPromptEditHold('b', 'editor-2')).toBe(true)
      announce('a')
      announce('b')

      // Each window sees both rows held, and neither head is drainable from either.
      for (const holds of [{ drainableQueueHead, queuedPromptEditHeld }, other]) {
        expect(holds.queuedPromptEditHeld('a')).toBe(true)
        expect(holds.queuedPromptEditHeld('b')).toBe(true)
        expect(holds.drainableQueueHead([{ id: 'a' }])).toBeUndefined()
        expect(holds.drainableQueueHead([{ id: 'b' }])).toBeUndefined()
      }

      expect(storedLease('a')?.ownerId).toBe('editor-1')
      expect(storedLease('b')?.ownerId).toBe('editor-2')

      // A heartbeat in each window renews its own lease and leaves the other's alone.
      vi.advanceTimersByTime(QUEUE_EDIT_HOLD_HEARTBEAT_MS)
      expect(storedLease('a')?.ownerId).toBe('editor-1')
      expect(storedLease('b')?.ownerId).toBe('editor-2')

      releaseQueuedPromptEditHold('a', 'editor-1')
      announce('a')

      expect(storedLease('a')).toBeUndefined()
      expect(storedLease('b')?.ownerId).toBe('editor-2')
      expect(queuedPromptEditHeld('b')).toBe(true)
      expect(other.queuedPromptEditHeld('a')).toBe(false)
      expect(other.$queuedPromptEditHolds.get()).toEqual({ b: 'editor-2' })
      other.resetQueuedPromptEditHoldsForTests()
    })

    it('never both win the same row', async () => {
      const other = await openAnotherWindow()

      expect(acquireQueuedPromptEditHold('a', 'editor-1')).toBe(true)
      expect(other.acquireQueuedPromptEditHold('a', 'editor-2')).toBe(false)
      expect(storedLease('a')?.ownerId).toBe('editor-1')
      // The loser cannot release or renew the winner's lease.
      other.releaseQueuedPromptEditHold('a', 'editor-2')
      expect(storedLease('a')?.ownerId).toBe('editor-1')
      other.resetQueuedPromptEditHoldsForTests()
    })

    it('settle on one owner when both wrote in the same instant: the stored record decides', () => {
      expect(acquireQueuedPromptEditHold('a', 'editor-1')).toBe(true)
      // The other window had read "free" before our write, and its write landed after ours.
      leaseFromAnotherWindow('a', Date.now() + QUEUE_EDIT_HOLD_TTL_MS, 'editor-2')

      // This window gives the row up, and never renews or removes the other owner's lease.
      expect(queuedPromptEditHeld('a', 'editor-2')).toBe(false)
      expect($queuedPromptEditHolds.get()).toEqual({ a: 'editor-2' })
      vi.advanceTimersByTime(QUEUE_EDIT_HOLD_HEARTBEAT_MS)
      releaseQueuedPromptEditHold('a', 'editor-1')
      expect(storedLease('a')?.ownerId).toBe('editor-2')
    })

    it("never removes or renews another owner's lease, even before it has heard of it", () => {
      expect(acquireQueuedPromptEditHold('a', 'editor-1')).toBe(true)
      // The other window's write has landed, and its storage event has not reached us yet.
      const theirs = { expiresAt: Date.now() + QUEUE_EDIT_HOLD_TTL_MS, ownerId: 'editor-2' }
      window.localStorage.setItem(queuedPromptEditHoldStorageKey('a'), JSON.stringify(theirs))

      window.dispatchEvent(new PageTransitionEvent('pagehide', { persisted: false }))
      expect(storedLease('a')).toEqual(theirs)

      vi.advanceTimersByTime(QUEUE_EDIT_HOLD_HEARTBEAT_MS)
      expect(storedLease('a')).toEqual(theirs)
    })

    it('ignores run-out leases during scans without deleting a freshly acquired lease', () => {
      const removeSpy = vi.spyOn(Storage.prototype, 'removeItem')

      try {
        leaseFromAnotherWindow('gone', Date.now() - 1)

        expect(queuedPromptEditHeld('gone')).toBe(false)
        expect($queuedPromptEditHolds.get()).toEqual({})
        expect(removeSpy).not.toHaveBeenCalledWith(`${QUEUE_EDIT_HOLD_KEY_PREFIX}gone`)
      } finally {
        removeSpy.mockRestore()
      }
    })
  })

  // Review 2: a row a drain is sending is not opened in an editor, in this window or another.
  describe('a row being sent', () => {
    it('cannot be taken for an edit until the send has settled', async () => {
      const other = await openAnotherWindow()

      expect(markQueuedEntrySubmitting('a')).toBe(true)
      expect(isQueuedEntrySubmitting('a')).toBe(true)
      expect(other.isQueuedEntrySubmitting('a')).toBe(true)
      expect(acquireQueuedPromptEditHold('a', 'editor-1')).toBe(false)
      expect(other.acquireQueuedPromptEditHold('a', 'editor-2')).toBe(false)
      expect(queuedPromptEditHeld('a')).toBe(false)

      clearQueuedEntrySubmitting('a')

      expect(other.isQueuedEntrySubmitting('a')).toBe(false)
      expect(other.acquireQueuedPromptEditHold('a', 'editor-2')).toBe(true)
      other.resetQueuedPromptEditHoldsForTests()
    })

    it('is not marked while an editor holds it', async () => {
      const other = await openAnotherWindow()

      other.acquireQueuedPromptEditHold('a', 'editor-2')

      expect(markQueuedEntrySubmitting('a')).toBe(false)
      expect(isQueuedEntrySubmitting('a')).toBe(false)
      other.resetQueuedPromptEditHoldsForTests()
    })

    it('stays marked for as long as the send runs, and a mark its window abandoned runs out', async () => {
      const other = await openAnotherWindow()

      markQueuedEntrySubmitting('a')
      vi.advanceTimersByTime(QUEUE_EDIT_HOLD_TTL_MS * 2)
      expect(other.isQueuedEntrySubmitting('a')).toBe(true)

      // The sending window is gone without clearing: no renewal, and the mark runs out.
      resetQueuedPromptEditHoldsForTests()
      window.localStorage.setItem(
        `hermes.desktop.composerQueueSubmitting.v1.b`,
        JSON.stringify({ expiresAt: Date.now() + 5_000, ownerId: 'crashed-window' })
      )
      expect(other.isQueuedEntrySubmitting('b')).toBe(true)
      vi.advanceTimersByTime(5_001)
      expect(other.isQueuedEntrySubmitting('b')).toBe(false)
      other.resetQueuedPromptEditHoldsForTests()
    })
  })

  // Review 4: the hold is on the row, not on the session key the row is queued under.
  it('stays on its row when the queue is re-keyed under it', () => {
    acquireQueuedPromptEditHold('a', 'editor-1')

    // The same entries, read from the queue under any key, old or new.
    expect(drainableQueueHead([{ id: 'a' }, { id: 'b' }])).toBeUndefined()
    expect(queuedPromptEditHeld('a')).toBe(true)
  })

  // Review 5: a window opened while another already holds a row learns of it at once, not on its
  // first storage event, so it is told when that hold ends either way.
  describe('a window opened while a row is already held', () => {
    it('publishes the hold at once and is told when it is released', async () => {
      window.localStorage.setItem(
        queuedPromptEditHoldStorageKey('a'),
        JSON.stringify({ expiresAt: Date.now() + QUEUE_EDIT_HOLD_TTL_MS, ownerId: 'first-window' })
      )

      const cold = await openAnotherWindow()

      // No storage event has reached it yet.
      expect(cold.$queuedPromptEditHolds.get()).toEqual({ a: 'first-window' })
      const seen = vi.fn()
      const stop = cold.$queuedPromptEditHolds.listen(seen)

      window.localStorage.removeItem(queuedPromptEditHoldStorageKey('a'))
      announce('a')

      expect(seen).toHaveBeenCalledTimes(1)
      expect(cold.$queuedPromptEditHolds.get()).toEqual({})
      stop()
    })

    it('arms the expiry of that hold and is told when it runs out', async () => {
      window.localStorage.setItem(
        queuedPromptEditHoldStorageKey('a'),
        JSON.stringify({ expiresAt: Date.now() + 5_000, ownerId: 'crashed-window' })
      )

      const cold = await openAnotherWindow()
      const seen = vi.fn()
      const stop = cold.$queuedPromptEditHolds.listen(seen)

      expect(vi.getTimerCount()).toBeGreaterThan(0)
      expect(cold.queuedPromptEditHeld('a')).toBe(true)
      // No storage event at all: only the timer armed at start-up can deliver this.
      vi.advanceTimersByTime(5_002)

      expect(seen).toHaveBeenCalledTimes(1)
      expect(cold.$queuedPromptEditHolds.get()).toEqual({})
      expect(cold.queuedPromptEditHeld('a')).toBe(false)
      stop()
    })
  })

  it("renews this window's leases on a heartbeat for as long as the editor holds the row", () => {
    acquireQueuedPromptEditHold('a', 'editor-1')
    const first = storedLease('a')!.expiresAt

    vi.advanceTimersByTime(QUEUE_EDIT_HOLD_HEARTBEAT_MS)
    expect(storedLease('a')!.expiresAt).toBe(first + QUEUE_EDIT_HOLD_HEARTBEAT_MS)

    // Long past one TTL: still held here, and still a live lease for other windows.
    vi.advanceTimersByTime(QUEUE_EDIT_HOLD_TTL_MS * 3)
    expect(queuedPromptEditHeld('a')).toBe(true)
    expect(storedLease('a')!.expiresAt).toBeGreaterThan(Date.now())
  })

  // Review 6: an unload that can still be called off must not cost the editor its hold.
  describe('page teardown', () => {
    it('keeps the hold through a beforeunload, which the user may cancel', () => {
      acquireQueuedPromptEditHold('a', 'editor-1')

      const event = new Event('beforeunload', { cancelable: true })
      window.dispatchEvent(event)

      expect(storedLease('a')?.ownerId).toBe('editor-1')
      expect(queuedPromptEditHeld('a')).toBe(true)
      // Not for one tick either: nothing was scheduled to put it back, because nothing took it.
      vi.advanceTimersByTime(1)
      expect(storedLease('a')?.ownerId).toBe('editor-1')
    })

    it('removes its leases and send marks on a confirmed pagehide, and only its own', () => {
      acquireQueuedPromptEditHold('a', 'editor-1')
      markQueuedEntrySubmitting('s')
      leaseFromAnotherWindow('b', Date.now() + QUEUE_EDIT_HOLD_TTL_MS)

      window.dispatchEvent(new PageTransitionEvent('pagehide', { persisted: false }))

      expect(storedLease('a')).toBeUndefined()
      expect(window.localStorage.getItem('hermes.desktop.composerQueueSubmitting.v1.s')).toBeNull()
      expect(storedLease('b')?.ownerId).toBe('other-window')
    })

    it('keeps its leases when the page only goes into the back/forward cache', () => {
      acquireQueuedPromptEditHold('a', 'editor-1')

      window.dispatchEvent(new PageTransitionEvent('pagehide', { persisted: true }))

      expect(storedLease('a')?.ownerId).toBe('editor-1')
    })
  })

  it('lets a lease that is not renewed run out, and publishes that', () => {
    leaseFromAnotherWindow('a', Date.now() + 5_000, 'crashed-window')
    const seen = vi.fn()
    const stop = $queuedPromptEditHolds.listen(seen)

    expect(queuedPromptEditHeld('a')).toBe(true)
    vi.advanceTimersByTime(5_002)

    expect(queuedPromptEditHeld('a')).toBe(false)
    expect(seen).toHaveBeenCalledTimes(1)
    stop()
  })

  it('keeps holding in memory when storage cannot be written', () => {
    const setItem = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new Error('quota')
    })

    try {
      expect(acquireQueuedPromptEditHold('a', 'editor-1')).toBe(true)
      expect(queuedPromptEditHeld('a')).toBe(true)
      expect(acquireQueuedPromptEditHold('a', 'editor-2')).toBe(false)
    } finally {
      setItem.mockRestore()
    }
  })
})
