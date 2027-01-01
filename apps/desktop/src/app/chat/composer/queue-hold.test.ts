// @vitest-environment jsdom
// HADESK-57: the owner holds its queue after a person's Stop (`session.interrupt` `hold_queue`). The
// panel's "paused" state and Resume must follow that hold exactly, or held work is either shown
// paused while it runs, or held with no Resume to release it.
import { afterEach, expect, it, vi } from 'vitest'

import { USER_STOP } from '@/api/pending-stops'
import { stopHoldNotStored, stopInterruptParams } from '@/app/session/hooks/use-prompt-actions/stop-turn'
import {
  $queuedPromptsBySession,
  enqueueQueuedPrompt,
  getQueuedPrompts,
  isQueueParked,
  migrateQueuedPrompts,
  parkQueuedPrompts,
  reconcileOwnerQueueHold,
  shouldAutoDrain,
  unparkQueuedPrompts
} from '@/store/composer-queue'
import { reconcilePendingSubmissions } from '@/store/pending-submissions'
import { $sessions } from '@/store/session'
import type { SessionInfo } from '@/types/hermes'

import { resumeParkedQueue } from './discard-lost-prompt'

const held = [{ admission_id: 'adm-1', input_id: 'in-1', status: 'queued', user: 'next' }]

afterEach(() => {
  for (const key of Object.keys($queuedPromptsBySession.get())) {
    unparkQueuedPrompts(key)
  }

  $queuedPromptsBySession.set({})
  $sessions.set([])
})

it('keeps the queue paused, with Resume, when the owner refuses to release its hold', async () => {
  reconcilePendingSubmissions('resume-refused', held, { epoch: 'e', sequence: 1 }, true)
  expect(isQueueParked('resume-refused')).toBe(true)

  const request = vi.fn(async () => {
    throw new Error('gateway unreachable')
  })

  await expect(resumeParkedQueue('resume-refused', 'resume-refused', request as never)).rejects.toThrow()
  expect(request).toHaveBeenCalledWith('prompt.resume_queue', { session_id: 'resume-refused' })
  expect(isQueueParked('resume-refused')).toBe(true)

  request.mockResolvedValueOnce({} as never)
  await resumeParkedQueue('resume-refused', 'resume-refused', request as never)
  expect(isQueueParked('resume-refused')).toBe(false)
})

it('lets no older snapshot lift the hold a newer one reported', () => {
  reconcilePendingSubmissions('fenced', held, { epoch: 'e', sequence: 10 }, true)
  // A delayed answer read before the Stop arrives after the newer, held snapshot.
  reconcilePendingSubmissions('fenced', held, { epoch: 'e', sequence: 5 }, false)

  expect(isQueueParked('fenced')).toBe(true)

  reconcilePendingSubmissions('fenced', held, { epoch: 'e', sequence: 11 }, false)
  expect(isQueueParked('fenced')).toBe(false)
})

it('asks the owner to hold a compressed chat’s queue, parked under its lineage root', () => {
  const tip = { _lineage_root_id: 'root', id: 'tip' } as SessionInfo

  $sessions.set([tip])
  $queuedPromptsBySession.set({
    root: [{ attachments: [], id: 'adm-1', queuedAt: 0, serverStatus: 'queued', text: 'next' }]
  })
  reconcileOwnerQueueHold('root', true)

  expect(stopInterruptParams('runtime', ['tip', 'runtime'])).toEqual({
    session_id: 'runtime',
    hold_queue: true,
    [USER_STOP]: true
  })
})

it("marks a person's Stop even with nothing to hold, never Send now's interrupt", () => {
  $queuedPromptsBySession.set({
    held: [{ attachments: [], id: 'adm-1', queuedAt: 0, serverStatus: 'queued', text: 'next' }]
  })
  reconcileOwnerQueueHold('held', true)

  expect(stopInterruptParams('runtime', ['idle'])).toEqual({ session_id: 'runtime', [USER_STOP]: true })

  const advance = stopInterruptParams('runtime', ['held'], 'advance')

  expect(advance).toEqual({ session_id: 'runtime' })
  expect(USER_STOP in advance).toBe(false)
})

// HADESK-1543: a stopped queue re-homes onto the key the panel reads next (a provisional id becoming
// the stored one), and the bookkeeping that lets the owner lift that pause has to travel with it.
const moving = [{ admission_id: 'adm-mig', input_id: 'in-mig', status: 'queued', user: 'waiting' }]

it('lets the owner release a hold that migrated with its queue', () => {
  $queuedPromptsBySession.set({})
  reconcilePendingSubmissions('before', moving, { epoch: 'e', sequence: 10 }, true)
  expect(isQueueParked('before')).toBe(true)

  expect(migrateQueuedPrompts('before', 'after')).toBe(true)
  expect(isQueueParked('after')).toBe(true)

  reconcilePendingSubmissions('after', moving, { epoch: 'e', sequence: 11 }, false)

  expect(isQueueParked('after')).toBe(false)
  expect(getQueuedPrompts('after').map(entry => entry.id)).toEqual(['adm-mig'])
})

it('keeps a migrated hold until the owner reports it after the hold', () => {
  $queuedPromptsBySession.set({})
  reconcilePendingSubmissions('late-src', moving, { epoch: 'e', sequence: 10 }, true)
  migrateQueuedPrompts('late-src', 'late-dst')

  // A delayed snapshot read before the hold reaches the new key first: it still predates the Stop.
  reconcilePendingSubmissions('late-dst', moving, { epoch: 'e', sequence: 7 }, false)
  expect(isQueueParked('late-dst')).toBe(true)

  reconcilePendingSubmissions('late-dst', moving, { epoch: 'e', sequence: 11 }, false)
  expect(isQueueParked('late-dst')).toBe(false)
  expect(getQueuedPrompts('late-dst').map(entry => entry.id)).toEqual(['adm-mig'])
})

it('keeps a local Stop at the destination through the owner’s own hold and release', () => {
  $queuedPromptsBySession.set({})
  enqueueQueuedPrompt('local-dst', { attachments: [], text: 'one of mine' })
  expect(parkQueuedPrompts('local-dst')).toBe(true)

  reconcilePendingSubmissions('local-src', moving, { epoch: 'e', sequence: 10 }, true)
  migrateQueuedPrompts('local-src', 'local-dst')
  expect(isQueueParked('local-dst')).toBe(true)

  reconcilePendingSubmissions('local-dst', moving, { epoch: 'e', sequence: 11 }, true)
  reconcilePendingSubmissions('local-dst', moving, { epoch: 'e', sequence: 12 }, false)

  expect(isQueueParked('local-dst')).toBe(true)
})

it('lets the owner’s release lift a Stop over nothing but its own rows', () => {
  $queuedPromptsBySession.set({})
  reconcilePendingSubmissions('server-stop', moving, { epoch: 'e', sequence: 10 }, true)
  expect(isQueueParked('server-stop')).toBe(true)

  // Halted again in this window while the queue is nothing but the owner's own rows: only the owner
  // can run those, so its release still lifts the pause.
  expect(parkQueuedPrompts('server-stop')).toBe(true)

  reconcilePendingSubmissions('server-stop', moving, { epoch: 'e', sequence: 11 }, false)
  expect(isQueueParked('server-stop')).toBe(false)
})

it('keeps the later hold fence when a migration meets an older one', () => {
  $queuedPromptsBySession.set({})
  reconcilePendingSubmissions('fence-dst', moving, { epoch: 'e', sequence: 5 }, false)
  reconcilePendingSubmissions('fence-src', moving, { epoch: 'e', sequence: 10 }, true)

  migrateQueuedPrompts('fence-src', 'fence-dst')

  // A release read at 7 is older than the migrated Stop at 10.
  reconcilePendingSubmissions('fence-dst', moving, { epoch: 'e', sequence: 7 }, false)
  expect(isQueueParked('fence-dst')).toBe(true)

  reconcilePendingSubmissions('fence-dst', moving, { epoch: 'e', sequence: 11 }, false)
  expect(isQueueParked('fence-dst')).toBe(false)
})

it('keeps a locally stopped queue that migrates onto an owner-held one', () => {
  $queuedPromptsBySession.set({})
  reconcilePendingSubmissions('owned-dst', moving, { epoch: 'e', sequence: 10 }, true)
  expect(isQueueParked('owned-dst')).toBe(true)

  enqueueQueuedPrompt('mine-src', { attachments: [], text: 'one of mine' })
  expect(parkQueuedPrompts('mine-src')).toBe(true)

  migrateQueuedPrompts('mine-src', 'owned-dst')
  expect(isQueueParked('owned-dst')).toBe(true)

  // The owner lets go: the user's own Stop still holds the queue.
  reconcilePendingSubmissions('owned-dst', moving, { epoch: 'e', sequence: 11 }, false)
  expect(isQueueParked('owned-dst')).toBe(true)
})

it('keeps a server-only Stop through a release read before it', () => {
  $queuedPromptsBySession.set({})
  reconcilePendingSubmissions('stopping', moving, { epoch: 'e', sequence: 9 }, false)
  expect(parkQueuedPrompts('stopping')).toBe(true)

  // The `session.interrupt` is in flight: a `queue_held: false` snapshot read before it lands.
  reconcilePendingSubmissions('stopping', moving, { epoch: 'e', sequence: 10 }, false)
  expect(isQueueParked('stopping')).toBe(true)

  reconcilePendingSubmissions('stopping', moving, { epoch: 'e', sequence: 11 }, true)
  reconcilePendingSubmissions('stopping', moving, { epoch: 'e', sequence: 12 }, false)
  expect(isQueueParked('stopping')).toBe(false)
})

it('lets the owner’s release lift a Stop over a queue that also holds its rows', () => {
  $queuedPromptsBySession.set({})
  reconcilePendingSubmissions('mixed', moving, { epoch: 'e', sequence: 10 }, false)
  enqueueQueuedPrompt('mixed', { attachments: [], text: 'mine too' })
  expect(parkQueuedPrompts('mixed')).toBe(true)

  reconcilePendingSubmissions('mixed', moving, { epoch: 'e', sequence: 11 }, true)
  reconcilePendingSubmissions('mixed', moving, { epoch: 'e', sequence: 12 }, false)

  // Only the owner can run its own row: once it lets go, the local prompt must flow again.
  expect(
    shouldAutoDrain({ isBusy: false, parked: isQueueParked('mixed'), queueLength: getQueuedPrompts('mixed').length })
  ).toBe(true)
})

it('takes the destination’s later snapshot when a migration meets it', () => {
  $queuedPromptsBySession.set({})
  reconcilePendingSubmissions('newer-dst', moving, { epoch: 'e', sequence: 12 }, false)
  reconcilePendingSubmissions('newer-src', moving, { epoch: 'e', sequence: 10 }, true)

  migrateQueuedPrompts('newer-src', 'newer-dst')

  // The destination already saw the release: the migrated Stop is older news there.
  expect(isQueueParked('newer-src')).toBe(false)
  expect(isQueueParked('newer-dst')).toBe(false)
})

it('keeps the source’s later snapshot and its hold across a migration', () => {
  $queuedPromptsBySession.set({})
  reconcilePendingSubmissions('older-dst', moving, { epoch: 'e', sequence: 5 }, false)
  reconcilePendingSubmissions('held-src', moving, { epoch: 'e', sequence: 20 }, true)

  migrateQueuedPrompts('held-src', 'older-dst')
  expect(isQueueParked('older-dst')).toBe(true)

  // A release read at 10 predates the hold the entries carried; only a later one lifts it.
  reconcilePendingSubmissions('older-dst', moving, { epoch: 'e', sequence: 10 }, false)
  expect(isQueueParked('older-dst')).toBe(true)

  reconcilePendingSubmissions('older-dst', moving, { epoch: 'e', sequence: 21 }, false)
  expect(isQueueParked('older-dst')).toBe(false)
})

it('keeps a source Stop that no owner snapshot has confirmed yet', () => {
  $queuedPromptsBySession.set({})
  reconcilePendingSubmissions('unconfirmed-src', moving, { epoch: 'e', sequence: 9 }, false)
  expect(parkQueuedPrompts('unconfirmed-src')).toBe(true)
  reconcilePendingSubmissions('unconfirmed-dst', moving, { epoch: 'e', sequence: 10 }, false)

  // The destination's newer release cannot lift a Stop the owner has not answered yet.
  migrateQueuedPrompts('unconfirmed-src', 'unconfirmed-dst')
  expect(isQueueParked('unconfirmed-dst')).toBe(true)

  reconcilePendingSubmissions('unconfirmed-dst', moving, { epoch: 'e', sequence: 11 }, true)
  reconcilePendingSubmissions('unconfirmed-dst', moving, { epoch: 'e', sequence: 12 }, false)
  expect(isQueueParked('unconfirmed-dst')).toBe(false)
})

it('keeps a destination Stop that no owner snapshot has confirmed yet', () => {
  $queuedPromptsBySession.set({})
  reconcilePendingSubmissions('unconfirmed-to', moving, { epoch: 'e', sequence: 9 }, false)
  expect(parkQueuedPrompts('unconfirmed-to')).toBe(true)
  reconcilePendingSubmissions('unconfirmed-from', moving, { epoch: 'e', sequence: 10 }, false)

  migrateQueuedPrompts('unconfirmed-from', 'unconfirmed-to')

  expect(isQueueParked('unconfirmed-to')).toBe(true)
})

it('warns only when the owner served the Stop but could not store its queue hold', () => {
  // `hold_stored: false`: the turn stopped and this owner holds the queue, but a restart would release it.
  expect(stopHoldNotStored({ execution_state: 'idle', hold_stored: false })).toBe(true)
  expect(stopHoldNotStored({ execution_state: 'idle' })).toBe(false)
  expect(stopHoldNotStored({ execution_state: 'idle', hold_stored: true })).toBe(false)
  expect(stopHoldNotStored(undefined)).toBe(false)
})
