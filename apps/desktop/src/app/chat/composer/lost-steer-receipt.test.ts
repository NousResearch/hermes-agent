// @vitest-environment jsdom
import { JsonRpcGatewayError } from '@hermes/shared'
import { afterAll, afterEach, expect, it, vi } from 'vitest'

import { $queuedPromptsBySession } from '@/store/composer-queue'
import { $connectionSockets } from '@/store/connection-sockets'
import { reconcilePendingSubmissions } from '@/store/pending-submissions'
import { $gatewayState, $sessions } from '@/store/session'
import { $sessionStates, $sessionTiles, $workingSessionIds } from '@/store/session-states'

import * as receipts from './lost-steer-receipt'

const { RECEIPT_RECHECK_WINDOW_MS, steerQueuedPromptReconciled } = receipts

// Test files share one worker and its stores, and nanostores unmounts a store a second after its last listener
// left. Held mounted, this one starts no such timers here and its own subscriptions stay out of the counts.
afterAll($workingSessionIds.listen(() => undefined))

afterEach(() => {
  vi.restoreAllMocks()
  vi.useRealTimers()
  $queuedPromptsBySession.set({})
  $sessions.set([])
  $sessionStates.set({})
  $gatewayState.set('idle')
})

const stores = [
  $workingSessionIds,
  $sessions,
  $sessionTiles,
  $connectionSockets,
  $gatewayState,
  $queuedPromptsBySession
]
const listenerCounts = () => stores.map(store => store.lc)
const working = (busy: boolean) => $sessionStates.set({ 'runtime-1': { busy, storedSessionId: 'stored' } as never })
const lost = new Error('gateway connection closed')

function deferred<T>() {
  let resolve!: (value: T) => void
  let reject!: (error: unknown) => void
  const promise = new Promise<T>((res, rej) => ((resolve = res), (reject = rej)))

  return { promise, reject, resolve }
}

let admissions = 0
let admission = ''

const moveCard = () =>
  reconcilePendingSubmissions('stored', [
    { admission_id: admission, status: 'started', user: 'later please', controls: [] }
  ])

/** A lost Steer whose receipt reads are answered by the test, one deferred per read. Each test steers
 *  its own admission so an unresolved one never joins the next. */
function lostSteer() {
  admission = `adm-${++admissions}`
  reconcilePendingSubmissions('stored', [
    { admission_id: admission, status: 'queued', user: 'later please', controls: ['steer', 'replace'] }
  ])
  const reads: ReturnType<typeof deferred<unknown>>[] = []

  const request = vi.fn((method: string, params: Record<string, unknown>) => {
    if (method === 'prompt.steer_queued') {
      return Promise.reject(lost)
    }

    const read = deferred<unknown>()
    reads.push(read)

    return read.promise.then(body => ({ admission_id: params.admission_id, ...(body as object) }))
  })

  const settled = { value: undefined as unknown }
  const outcome = steerQueuedPromptReconciled('runtime-1', 'stored', admission, request as never)
  outcome.then(
    value => (settled.value = value),
    error => (settled.value = error)
  )

  return { outcome, reads, request, settled }
}

const flush = () =>
  vi.isFakeTimers() ? vi.advanceTimersByTimeAsync(0) : new Promise(resolve => setTimeout(resolve, 0))

function useFakeClock() {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
  vi.spyOn(globalThis, 'setTimeout')
  vi.spyOn(globalThis, 'clearTimeout')
}

/** Every listener this module added is gone, and so is its timer. Only its own: the shared worker may hold others. */
function expectReleased(before: number[]) {
  expect(listenerCounts()).toEqual(before)

  if (vi.isFakeTimers()) {
    const { calls, results } = vi.mocked(setTimeout).mock
    const timers = results.filter((_, i) => calls[i][1] === RECEIPT_RECHECK_WINDOW_MS).map(({ value }) => value)
    expect(timers).toHaveLength(1)
    expect(clearTimeout).toHaveBeenCalledWith(timers[0])
  }
}

const sends = (request: ReturnType<typeof vi.fn>) =>
  request.mock.calls.filter(([m]) => m === 'prompt.steer_queued').length

it.each([
  ['the turn settles', () => (working(true), () => working(false))],
  ['the owner reconnects', () => ($gatewayState.set('closed'), () => $gatewayState.set('open'))],
  ['the card moves', () => moveCard]
])('a wake that lands while a receipt read is in flight is not lost: %s', async (_name, arrange) => {
  const wake = arrange()
  const before = listenerCounts()
  const { outcome, reads, request } = lostSteer()
  await vi.waitFor(() => expect(reads).toHaveLength(1))

  wake() // during the read: the read's answer may predate it
  reads[0].resolve({ status: 'started' })

  await vi.waitFor(() => expect(reads).toHaveLength(2))
  reads[1].resolve({ status: 'terminal', outcome: 'steered' })
  await expect(outcome).resolves.toBe('steered')
  expect(sends(request)).toBe(1)
  expectReleased(before)
})

it('an open delivery with no further event ends unconfirmed after the wall-clock window and releases every listener', async () => {
  useFakeClock()
  working(true)
  const before = listenerCounts()
  const { reads, request, settled } = lostSteer()
  await vi.waitFor(() => expect(reads).toHaveLength(1))
  reads[0].resolve({ status: 'started' })
  await vi.advanceTimersByTimeAsync(RECEIPT_RECHECK_WINDOW_MS - 1_000)
  expect(settled.value).toBeUndefined()

  await vi.advanceTimersByTimeAsync(1_000)
  expect(settled.value).toBe('unknown')
  expect(request).toHaveBeenCalledTimes(2)
  expectReleased(before)
})

it('a receipt read that never answers is bounded by the same window', async () => {
  useFakeClock()
  const before = listenerCounts()
  const { reads, settled } = lostSteer()
  await vi.waitFor(() => expect(reads).toHaveLength(1))

  await vi.advanceTimersByTimeAsync(RECEIPT_RECHECK_WINDOW_MS)
  expect(settled.value).toBe('unknown')
  expectReleased(before)
})

it('cancelling an open reconciliation ends it unconfirmed, reads no more, and releases listeners and timer', async () => {
  useFakeClock()
  working(true)
  const before = listenerCounts()
  const { outcome, reads, request } = lostSteer()
  await vi.waitFor(() => expect(reads).toHaveLength(1))

  receipts.cancelLostSteerReconciliation('stored', admission)
  await expect(outcome).resolves.toBe('unknown')
  reads[0].resolve({ status: 'started' })
  working(false)
  await flush()

  expect(request).toHaveBeenCalledTimes(2)
  expectReleased(before)

  // A new Steer after a cancel is a fresh attempt, not a join on the cancelled one.
  void steerQueuedPromptReconciled('runtime-1', 'stored', admission, request as never)
  expect(sends(request)).toBe(2)
  receipts.cancelLostSteerReconciliation('stored', admission)
})

it('an ambiguous loss read queued is not reported not sent just because the local turn state reads idle', async () => {
  working(false) // possibly stale: the owner's turn may still be live
  const { outcome, reads, request, settled } = lostSteer()
  await vi.waitFor(() => expect(reads).toHaveLength(1))
  reads[0].resolve({ status: 'queued' })
  await flush()
  expect(settled.value).toBeUndefined()

  // The owner's fanout then moves the card: the steer reached the turn after all.
  moveCard()
  await vi.waitFor(() => expect(reads).toHaveLength(2))
  reads[1].resolve({ status: 'terminal', outcome: 'steered' })
  await expect(outcome).resolves.toBe('steered')
  expect(sends(request)).toBe(1)
})

it.each([
  ['completed', 'ran_separately'],
  ['failed', 'ran_separately_failed']
])(
  'a lost steer whose card then ran as its own turn (%s) resolves as ran separately, sent once',
  async (settled, verdict) => {
    working(true)
    const { outcome, reads, request } = lostSteer()
    await vi.waitFor(() => expect(reads).toHaveLength(1))
    reads[0].resolve({ status: 'started' })

    working(false)
    await vi.waitFor(() => expect(reads).toHaveLength(2))
    reads[1].resolve({ status: 'terminal', outcome: settled })
    await expect(outcome).resolves.toBe(verdict)
    expect(sends(request)).toBe(1)
  }
)

it('cancelling before the steer itself answers never sends it twice and reads nothing after', async () => {
  working(true)
  reconcilePendingSubmissions('stored', [
    { admission_id: 'adm-send', status: 'queued', user: 'later please', controls: ['steer', 'replace'] }
  ])
  const steer = deferred<unknown>()
  const request = vi.fn((method: string) =>
    method === 'prompt.steer_queued' ? steer.promise : new Promise(() => undefined)
  )
  const first = steerQueuedPromptReconciled('runtime-1', 'stored', 'adm-send', request as never)

  receipts.cancelLostSteerReconciliation('stored', 'adm-send')
  const second = steerQueuedPromptReconciled('runtime-1', 'stored', 'adm-send', request as never)
  expect(second).toBe(first) // still joined: the first send has not answered
  steer.reject(lost)

  await expect(first).resolves.toBe('unknown')
  expect(request.mock.calls.map(([method]) => method)).toEqual(['prompt.steer_queued'])
})

it.each(['admission_started', 'profile_mismatch', 'runtime_retired', 'runtime_draining', 'stale_epoch'])(
  'rethrows explicit gateway refusal %s immediately without polling prompt.receipt',
  async reason => {
    working(true)
    const refusal = new JsonRpcGatewayError(`Refused: ${reason}`, { data: { reason } })
    const request = vi.fn((_method: string) => Promise.reject(refusal))

    await expect(steerQueuedPromptReconciled('runtime-1', 'stored', 'adm-refused', request as never)).rejects.toBe(
      refusal
    )
    expect(request.mock.calls.map(([method]) => method)).toEqual(['prompt.steer_queued'])
  }
)
