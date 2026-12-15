import { JsonRpcGatewayError } from '@hermes/shared'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import type { HermesGateway } from '@/hermes'
import { I18nProvider } from '@/i18n/context'
import { en } from '@/i18n/en'
import { $queuedPromptsBySession, enqueueQueuedPrompt, getQueuedPrompts } from '@/store/composer-queue'
import { $notifications, clearNotifications } from '@/store/notifications'
import { reconcilePendingSubmissions } from '@/store/pending-submissions'
import { $gatewayState, $sessions } from '@/store/session'
import { $sessionStates } from '@/store/session-states'

import { cancelLostSteerReconciliation } from './lost-steer-receipt'
import { renderComposerQueueSlot } from './queue-slot'

afterEach(() => {
  cancelLostSteerReconciliation('stored', 'adm-1') // an open one must not join the next test's Steer
  cleanup()
  $queuedPromptsBySession.set({})
  $sessions.set([])
  $sessionStates.set({})
  $gatewayState.set('idle')
  clearNotifications()
  localStorage.clear()
})

function renderSlot(
  request = vi.fn(async () => ({})),
  overrides: Partial<Parameters<typeof renderComposerQueueSlot>[0]> = {}
) {
  const inputs = {
    activeQueueSessionKey: 'stored',
    beginQueuedEdit: vi.fn(),
    busy: true,
    drainNextQueued: vi.fn(async () => undefined),
    exitQueuedEdit: vi.fn(),
    gateway: { request } as unknown as HermesGateway,
    queueEdit: null,
    queueParked: false,
    queuedPrompts: getQueuedPrompts('stored'),
    sendQueuedNow: vi.fn(),
    sessionId: 'runtime-1',
    steerQueuedNow: vi.fn(),
    t: en,
    ...overrides
  }

  render(
    <I18nProvider configClient={{ getConfig: async () => ({}), saveConfig: async () => ({ ok: true }) }}>
      {renderComposerQueueSlot(inputs)}
    </I18nProvider>
  )

  return inputs
}

async function expand() {
  fireEvent.click(await screen.findByRole('button', { name: /queued/i }))
}

function rowButtons(text: string) {
  let row: HTMLElement | null = screen.getByText(text)

  while (row && !row.querySelector(`[aria-label="${en.composer.queueDelete}"]`)) {
    row = row.parentElement
  }

  return within(row as HTMLElement)
}

const labels = (row: ReturnType<typeof within>) =>
  row
    .queryAllByRole('button')
    .map((button: HTMLElement) => button.getAttribute('aria-label'))
    .filter(Boolean)

it('Delete on a server-queued card cancels its admission at the authority', async () => {
  reconcilePendingSubmissions('stored', [{ admission_id: 'adm-1', status: 'queued', user: 'later please' }])
  const request = vi.fn(async () => ({ admission_id: 'adm-1', status: 'terminal', outcome: 'cancelled' }))
  renderSlot(request)

  fireEvent.click(await screen.findByRole('button', { name: /queued/i }))
  fireEvent.click(screen.getByRole('button', { name: en.composer.queueDelete }))

  await vi.waitFor(() => expect(request).toHaveBeenCalledWith('prompt.cancel', { session_id: 'runtime-1', admission_id: 'adm-1' }))
})

it('a server-queued card shows the Steer and Edit its owner serves, and never Next (RT-35)', async () => {
  reconcilePendingSubmissions('stored', [
    { admission_id: 'adm-1', status: 'queued', user: 'later please', controls: ['steer', 'replace'] }
  ])
  enqueueQueuedPrompt('stored', { text: 'local words', attachments: [] })
  renderSlot()

  await expand()
  expect(labels(rowButtons('later please')).sort()).toEqual(
    [en.composer.queueDelete, en.composer.queueEdit, en.composer.queueSteer].sort()
  )
  // The local row keeps its own controls, Next included.
  expect(labels(rowButtons('local words'))).toContain(en.composer.queueSendNext)
})

it('a server-queued card from an owner without the queued-row verbs keeps only Delete', async () => {
  reconcilePendingSubmissions('stored', [{ admission_id: 'adm-1', status: 'queued', user: 'later please' }])
  renderSlot()
  await expand()

  expect(labels(rowButtons('later please'))).toEqual([en.composer.queueDelete])
})

it('Steer on a server-queued card asks the authority to steer that admission', async () => {
  reconcilePendingSubmissions('stored', [
    { admission_id: 'adm-1', status: 'queued', user: 'later please', controls: ['steer', 'replace'] }
  ])
  const request = vi.fn(async () => ({ admission_id: 'adm-1', status: 'terminal', outcome: 'steered' }))
  const inputs = renderSlot(request)
  await expand()

  fireEvent.click(rowButtons('later please').getByRole('button', { name: en.composer.queueSteer }))

  await vi.waitFor(() =>
    expect(request).toHaveBeenCalledWith('prompt.steer_queued', { session_id: 'runtime-1', admission_id: 'adm-1' })
  )
  expect(inputs.steerQueuedNow).not.toHaveBeenCalled()
})

it('Edit on a server-queued card opens it in the composer', async () => {
  reconcilePendingSubmissions('stored', [
    { admission_id: 'adm-1', status: 'queued', user: 'later please', controls: ['steer', 'replace'] }
  ])
  const inputs = renderSlot()
  await expand()

  fireEvent.click(rowButtons('later please').getByRole('button', { name: en.composer.queueEdit }))

  expect(inputs.beginQueuedEdit).toHaveBeenCalledWith(expect.objectContaining({ id: 'adm-1', serverStatus: 'queued' }))
})

// EDGE-031: the steer's acknowledgement is lost (socket dropped) and its turn then ended. The owner's
// receipt says what the correction reached; the card is never re-sent and nothing claims it applied.
async function steerWithLostAck(receipt: (params: Record<string, unknown>) => unknown) {
  reconcilePendingSubmissions('stored', [
    { admission_id: 'adm-1', status: 'queued', user: 'later please', controls: ['steer', 'replace'] }
  ])
  const request = vi.fn(async (method: string, params: Record<string, unknown>) => {
    if (method === 'prompt.steer_queued') {
      throw new Error('gateway connection closed')
    }

    return receipt(params)
  })
  renderSlot(request as never)
  await expand()
  fireEvent.click(rowButtons('later please').getByRole('button', { name: en.composer.queueSteer }))
  await vi.waitFor(() => expect($notifications.get()).toHaveLength(1))

  // One steer, one read: never a second steer or a resubmit.
  expect(request.mock.calls.map(([method]) => method)).toEqual(['prompt.steer_queued', 'prompt.receipt'])

  return $notifications.get()[0]
}

it.each([
  ['consumed', en.composer.steerAnsweredTitle],
  ['needs_confirmation', en.composer.steerUnansweredTitle],
  ['unknown', en.composer.steerUnknownTitle],
  [undefined, en.composer.steerUnknownTitle]
])('a lost steer acknowledgement with %s evidence is reported from the receipt, never resent', async (evidence, title) => {
  const notice = await steerWithLostAck(params => ({
    admission_id: params.admission_id, status: 'terminal', outcome: 'interrupted', steer_evidence: evidence
  }))

  expect(notice).toMatchObject({ kind: 'warning', title })
})

// The steer never reached the turn, but the queue then ran the message as its own turn: it was
// delivered, so it is never reported "not sent" (which invites a duplicate), and never resent.
it.each([
  ['completed', 'info', en.composer.steerRanSeparatelyTitle],
  ['failed', 'warning', en.composer.steerRanSeparatelyFailedTitle]
])('a lost steer acknowledgement whose message ran as its own turn (%s) says so', async (outcome, kind, title) => {
  const notice = await steerWithLostAck(params => ({ admission_id: params.admission_id, status: 'terminal', outcome }))

  expect(notice).toMatchObject({ kind, title })
  expect(notice.title).not.toBe(en.composer.queueStuckTitle)
})

it.each([
  ['a terminal outcome this client does not know', { status: 'terminal', outcome: 'expired' }],
  ['a terminal receipt with no outcome', { status: 'terminal', outcome: null }],
  ['a status this client does not know', { status: 'archived', outcome: null }]
])('a lost steer acknowledgement read back as %s is unconfirmed, never not sent', async (_name, receipt) => {
  const notice = await steerWithLostAck(params => ({ admission_id: params.admission_id, ...receipt }))

  expect(notice).toMatchObject({ kind: 'warning', title: en.composer.steerUnknownTitle })
})

it('a lost steer acknowledgement whose chat changed owner meanwhile is unknown, not the old owner\'s evidence', async () => {
  const notice = await steerWithLostAck(params => {
    $sessions.set([{ id: 'stored', connection_id: 'elsewhere', profile: 'other' }] as never)

    return { admission_id: params.admission_id, status: 'terminal', outcome: 'interrupted', steer_evidence: 'consumed' }
  })

  expect(notice).toMatchObject({ kind: 'warning', title: en.composer.steerUnknownTitle })
})

// The first read cannot close delivery (offline, still queued under a live turn, in transfer): the
// card is read again when its turn settles or the owner reconnects. Never re-sent, never "not sent".
const working = (busy: boolean) => $sessionStates.set({ 'runtime-1': { busy, storedSessionId: 'stored' } as never })

async function steerWithOpenDelivery(steerError: unknown, receipts: (() => unknown)[]) {
  reconcilePendingSubmissions('stored', [
    { admission_id: 'adm-1', status: 'queued', user: 'later please', controls: ['steer', 'replace'] }
  ])
  const request = vi.fn(async (method: string, params: Record<string, unknown>) => {
    if (method === 'prompt.steer_queued') {
      throw steerError
    }

    const next = receipts.shift()

    return next ? { admission_id: params.admission_id, ...(next() as object) } : new Promise(() => undefined)
  })
  renderSlot(request as never)
  await expand()
  fireEvent.click(rowButtons('later please').getByRole('button', { name: en.composer.queueSteer }))
  await vi.waitFor(() => expect(request).toHaveBeenCalledTimes(2))

  return request
}

const methods = (request: ReturnType<typeof vi.fn>) => request.mock.calls.map(([method]) => method)
const lost = new Error('gateway connection closed')

it('a lost ack read as in transfer is read again when the turn settles, never reported not sent', async () => {
  working(true)
  const listeners = $gatewayState.lc
  const request = await steerWithOpenDelivery(lost, [
    () => ({ status: 'started' }),
    () => ({ status: 'terminal', outcome: 'interrupted', steer_evidence: 'needs_confirmation' })
  ])

  // A second Steer while it is open joins it: no second send.
  fireEvent.click(rowButtons('later please').getByRole('button', { name: en.composer.queueSteer }))
  await Promise.resolve()
  expect($notifications.get()).toEqual([])
  expect(methods(request)).toEqual(['prompt.steer_queued', 'prompt.receipt'])

  working(false)
  await vi.waitFor(() => expect($notifications.get()).toHaveLength(1))
  expect($notifications.get()[0]).toMatchObject({ kind: 'warning', title: en.composer.steerUnansweredTitle })
  expect(methods(request)).toEqual(['prompt.steer_queued', 'prompt.receipt', 'prompt.receipt'])
  expect($gatewayState.lc).toBe(listeners)
})

it('a lost ack whose receipt is unreachable is read again on reconnect', async () => {
  $gatewayState.set('closed')
  const request = await steerWithOpenDelivery(lost, [
    () => {
      throw new Error('offline')
    },
    () => ({ status: 'terminal', outcome: 'steered' })
  ])
  await Promise.resolve()
  expect($notifications.get()).toEqual([])

  $gatewayState.set('open')
  await vi.waitFor(() => expect(request).toHaveBeenCalledTimes(3))
  await Promise.resolve()
  expect($notifications.get()).toEqual([]) // it landed: nothing to report
})

it('a lost ack still queued is not reported not sent from the local turn state, only from the owner', async () => {
  working(true)
  const request = await steerWithOpenDelivery(lost, [
    () => ({ status: 'queued' }),
    () => ({ status: 'queued' }),
    () => ({ status: 'terminal', outcome: 'cancelled' })
  ])
  await Promise.resolve()
  expect($notifications.get()).toEqual([])

  // The turn settles and the owner still reads it queued: the chat looking idle here proves nothing.
  working(false)
  await vi.waitFor(() => expect(request).toHaveBeenCalledTimes(3))
  await new Promise(resolve => setTimeout(resolve, 0))
  expect($notifications.get()).toEqual([])

  // The card then leaves the queue withdrawn: now the owner shows it never reached any turn.
  reconcilePendingSubmissions('stored', [{ admission_id: 'adm-1', status: 'started', user: 'later please', controls: [] }])
  await vi.waitFor(() => expect($notifications.get()).toHaveLength(1))
  expect($notifications.get()[0]).toMatchObject({ kind: 'error', title: en.composer.queueStuckTitle })
  expect(methods(request)).toEqual(['prompt.steer_queued', 'prompt.receipt', 'prompt.receipt', 'prompt.receipt'])
})

it('an owner refusal is not sent at once, even under a live turn', async () => {
  working(true)
  const refused = new JsonRpcGatewayError('steer_unavailable', { code: 4001, data: { reason: 'steer_unavailable' } })
  const request = await steerWithOpenDelivery(refused, [() => ({ status: 'queued' })])

  await vi.waitFor(() => expect($notifications.get()).toHaveLength(1))
  expect($notifications.get()[0]).toMatchObject({ kind: 'error', title: en.composer.queueStuckTitle })
  expect(methods(request)).toEqual(['prompt.steer_queued', 'prompt.receipt'])
})

it('a pending recheck whose chat changes owner reports unconfirmed and reads no more', async () => {
  working(true)
  const listeners = $gatewayState.lc
  const request = await steerWithOpenDelivery(lost, [() => ({ status: 'started' })])
  await Promise.resolve()

  $sessions.set([{ id: 'stored', connection_id: 'elsewhere', profile: 'other' }] as never)
  await vi.waitFor(() => expect($notifications.get()).toHaveLength(1))
  expect($notifications.get()[0]).toMatchObject({ kind: 'warning', title: en.composer.steerUnknownTitle })
  expect(methods(request)).toEqual(['prompt.steer_queued', 'prompt.receipt'])
  expect($gatewayState.lc).toBe(listeners)
})
