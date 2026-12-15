import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import type { HermesGateway } from '@/hermes'
import { I18nProvider } from '@/i18n/context'
import { en } from '@/i18n/en'
import { $queuedPromptsBySession, enqueueQueuedPrompt, getQueuedPrompts } from '@/store/composer-queue'
import { $notifications, clearNotifications } from '@/store/notifications'
import { reconcilePendingSubmissions } from '@/store/pending-submissions'
import { $sessions } from '@/store/session'

import { renderComposerQueueSlot } from './queue-slot'

afterEach(() => { cleanup(); $queuedPromptsBySession.set({}); $sessions.set([]); clearNotifications(); localStorage.clear() })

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

it('a lost steer acknowledgement whose chat changed owner meanwhile is unknown, not the old owner\'s evidence', async () => {
  const notice = await steerWithLostAck(params => {
    $sessions.set([{ id: 'stored', connection_id: 'elsewhere', profile: 'other' }] as never)

    return { admission_id: params.admission_id, status: 'terminal', outcome: 'interrupted', steer_evidence: 'consumed' }
  })

  expect(notice).toMatchObject({ kind: 'warning', title: en.composer.steerUnknownTitle })
})

it('a refused steer whose receipt shows the card still queued keeps the plain failure', async () => {
  const notice = await steerWithLostAck(params => ({ admission_id: params.admission_id, status: 'queued' }))

  expect(notice).toMatchObject({ kind: 'error', title: en.composer.queueStuckTitle })
})
