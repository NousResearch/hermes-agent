import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import type { HermesGateway } from '@/hermes'
import { I18nProvider } from '@/i18n/context'
import { en } from '@/i18n/en'
import { $queuedPromptsBySession, enqueueQueuedPrompt, getQueuedPrompts } from '@/store/composer-queue'
import { reconcilePendingSubmissions } from '@/store/pending-submissions'

import { renderComposerQueueSlot } from './queue-slot'

afterEach(() => { cleanup(); $queuedPromptsBySession.set({}); localStorage.clear() })

function makeInputs(
  request = vi.fn(async () => ({})),
  overrides: Partial<Parameters<typeof renderComposerQueueSlot>[0]> = {}
) {
  return {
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
}

function renderSlot(
  request = vi.fn(async () => ({})),
  overrides: Partial<Parameters<typeof renderComposerQueueSlot>[0]> = {}
) {
  const inputs = makeInputs(request, overrides)
  const wrap = (next: Parameters<typeof renderComposerQueueSlot>[0]) => (
    <I18nProvider configClient={{ getConfig: async () => ({}), saveConfig: async () => ({ ok: true }) }}>
      {renderComposerQueueSlot(next)}
    </I18nProvider>
  )
  const view = render(wrap(inputs))

  return {
    ...inputs,
    rerender: (next: Partial<Parameters<typeof renderComposerQueueSlot>[0]> = {}) =>
      view.rerender(wrap({ ...inputs, queuedPrompts: getQueuedPrompts('stored'), ...next }))
  }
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

const EXPIRED_HOLD = { first_detected_at: 10, check_deadline_at: 40, remaining_s: 0 }

it('keeps queued follow-ups cancellable without exposing the detached batch', async () => {
  reconcilePendingSubmissions('stored', [
    { admission_id: 'head', status: 'unknown', user: 'running', detached_hold: EXPIRED_HOLD },
    { admission_id: 'sibling', status: 'unknown', user: 'also running', detached_hold: EXPIRED_HOLD },
    { admission_id: 'later', status: 'queued', user: 'follow-up', controls: ['steer', 'replace'] }
  ])
  const request = vi.fn(async () => ({ status: 'unverified' }))
  const inputs = renderSlot(request)

  expect(screen.getAllByRole('button', { name: en.composer.workerCheckAgain })).toHaveLength(1)
  expect(screen.getByRole('button', { name: en.composer.queued(1) })).toBeTruthy()
  expect(screen.queryByText(en.composer.queueLostNote)).toBeNull()
  expect(screen.queryByText(en.composer.queueLostDiscard)).toBeNull()
  expect(screen.queryByText('running')).toBeNull()
  expect(screen.queryByText('also running')).toBeNull()

  await expand()
  expect(screen.getByText('follow-up')).toBeTruthy()
  expect(screen.queryByText('running')).toBeNull()
  expect(screen.queryByText('also running')).toBeNull()
  expect(screen.queryByText(en.composer.queueLostNote)).toBeNull()
  expect(screen.queryByRole('button', { name: en.composer.queueLostDiscard })).toBeNull()
  expect(screen.queryByRole('button', { name: en.composer.queueResume })).toBeNull()

  const deleteButtons = screen.getAllByRole('button', { name: en.composer.queueDelete })
  expect(deleteButtons).toHaveLength(1)

  fireEvent.click(screen.getByRole('button', { name: en.composer.queueEdit }))
  expect(inputs.beginQueuedEdit).toHaveBeenCalledWith(expect.objectContaining({ id: 'later', serverStatus: 'queued' }))

  fireEvent.click(deleteButtons[0]!)
  await vi.waitFor(() =>
    expect(request).toHaveBeenCalledWith('prompt.cancel', { session_id: 'runtime-1', admission_id: 'later' })
  )
  expect(request).not.toHaveBeenCalledWith('prompt.resolve_unknown', expect.anything())

  fireEvent.click(screen.getByRole('button', { name: en.composer.workerCheckAgain }))
  await vi.waitFor(() =>
    expect(request).toHaveBeenCalledWith('prompt.recheck_detached_hold', {
      session_id: 'runtime-1',
      admission_id: 'head'
    })
  )
})

it('guards held-only, empty, missing-key, reordered, unheld-lost, local, and loading slots', async () => {
  expect(renderComposerQueueSlot(makeInputs())).toBeNull()

  reconcilePendingSubmissions('stored', [
    { admission_id: 'head', status: 'unknown', user: 'running', detached_hold: EXPIRED_HOLD },
    { admission_id: 'sibling', status: 'unknown', user: 'also running', detached_hold: EXPIRED_HOLD },
    { admission_id: 'pre-later', status: 'queued', user: 'pre-follow-up' }
  ])
  expect(renderComposerQueueSlot(makeInputs(undefined, { activeQueueSessionKey: null }))).toBeNull()

  reconcilePendingSubmissions('stored', [
    { admission_id: 'head', status: 'unknown', user: 'running', detached_hold: EXPIRED_HOLD },
    { admission_id: 'sibling', status: 'unknown', user: 'also running', detached_hold: EXPIRED_HOLD }
  ])

  const heldOnly = renderSlot()
  expect(screen.getByRole('button', { name: en.composer.workerCheckAgain })).toBeTruthy()
  expect(screen.queryByRole('button', { name: /queued/i })).toBeNull()
  expect(screen.queryByRole('button', { name: en.composer.queueLostDiscard })).toBeNull()

  // Follow-up before a held batch, plus parked state: held entries stay out of the count and Resume leaves them alone.
  const request = vi.fn(async () => ({}))
  const drainNextQueued = vi.fn(async () => undefined)
  reconcilePendingSubmissions('stored', [
    { admission_id: 'later', status: 'queued', user: 'follow-up' },
    { admission_id: 'head', status: 'unknown', user: 'running', detached_hold: EXPIRED_HOLD },
    { admission_id: 'sibling', status: 'unknown', user: 'also running', detached_hold: EXPIRED_HOLD }
  ])
  heldOnly.rerender({ busy: false, drainNextQueued, gateway: { request } as unknown as HermesGateway, queueParked: true })
  expect(screen.getByRole('button', { name: en.composer.workerCheckAgain })).toBeTruthy()
  expect(screen.getByRole('button', { name: en.composer.queuedPaused(1) })).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: en.composer.queueResume }))
  await vi.waitFor(() => expect(drainNextQueued).toHaveBeenCalledTimes(1))
  expect(request).not.toHaveBeenCalledWith('prompt.resolve_unknown', expect.anything())

  // An unheld unknown row remains discardable without exposing the held row.
  reconcilePendingSubmissions('stored', [
    { admission_id: 'head', status: 'unknown', user: 'running', detached_hold: EXPIRED_HOLD },
    { admission_id: 'lost', status: 'unknown', user: 'actually lost' }
  ])
  heldOnly.rerender({ gateway: { request } as unknown as HermesGateway, queueParked: false })
  expect(screen.getByRole('button', { name: en.composer.queuedPaused(1) })).toBeTruthy()
  expect(screen.getByText('actually lost')).toBeTruthy()
  expect(screen.queryByText('running')).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: en.composer.queueLostDiscard }))
  await vi.waitFor(() =>
    expect(request).toHaveBeenCalledWith('prompt.resolve_unknown', { session_id: 'runtime-1', admission_id: 'lost' })
  )

  // Deleting a local row removes only that local row and keeps held server entries intact.
  cleanup()
  request.mockClear()
  $queuedPromptsBySession.set({})
  localStorage.clear()
  reconcilePendingSubmissions('stored', [
    { admission_id: 'head', status: 'unknown', user: 'running', detached_hold: EXPIRED_HOLD },
    { admission_id: 'later', status: 'queued', user: 'follow-up' }
  ])
  enqueueQueuedPrompt('stored', { text: 'local note', attachments: [] })
  renderSlot(request, { sessionLoading: true })
  expect((screen.getByRole('button', { name: en.composer.workerCheckAgain }) as HTMLButtonElement).disabled).toBe(true)
  await expand()
  fireEvent.click(rowButtons('follow-up').getByRole('button', { name: en.composer.queueDelete }))
  expect(request).not.toHaveBeenCalled()
  fireEvent.click(rowButtons('local note').getByRole('button', { name: en.composer.queueDelete }))
  expect(getQueuedPrompts('stored').map(entry => entry.id)).toEqual(['head', 'later'])
})

it('preserves pause and queue panel state when the sibling appears or clears', async () => {
  reconcilePendingSubmissions('stored', [
    { admission_id: 'head', status: 'unknown', user: 'running', detached_hold: EXPIRED_HOLD },
    { admission_id: 'later', status: 'queued', user: 'follow-up' }
  ])
  const slot = renderSlot()

  fireEvent.click(screen.getByRole('button', { name: en.composer.workerLeavePaused }))
  expect(screen.getByRole('button', { name: /Chat paused.*Expand/ })).toBeTruthy()
  expect(screen.queryByRole('button', { name: en.composer.workerCheckAgain })).toBeNull()
  await expand()
  expect(screen.getByText('follow-up')).toBeTruthy()

  // Removing and re-adding a follow-up keeps the pause row mounted while resetting
  // the emptied queue panel back to collapsed.
  reconcilePendingSubmissions('stored', [
    { admission_id: 'head', status: 'unknown', user: 'running', detached_hold: EXPIRED_HOLD }
  ])
  slot.rerender()
  expect(screen.getByRole('button', { name: /Chat paused.*Expand/ })).toBeTruthy()
  expect(screen.queryByRole('button', { name: /queued/i })).toBeNull()

  reconcilePendingSubmissions('stored', [
    { admission_id: 'head', status: 'unknown', user: 'running', detached_hold: EXPIRED_HOLD },
    { admission_id: 'later-2', status: 'queued', user: 'second follow-up' }
  ])
  slot.rerender()
  expect(screen.getByRole('button', { name: /Chat paused.*Expand/ })).toBeTruthy()
  expect(screen.queryByText('second follow-up')).toBeNull()

  // Lifting and re-applying a hold must not remount the expanded queue panel.
  await expand()
  expect(screen.getByText('second follow-up')).toBeTruthy()
  reconcilePendingSubmissions('stored', [{ admission_id: 'later-2', status: 'queued', user: 'second follow-up' }])
  slot.rerender()
  expect(screen.queryByRole('button', { name: /Chat paused.*Expand/ })).toBeNull()
  expect(screen.getByText('second follow-up')).toBeTruthy()

  reconcilePendingSubmissions('stored', [
    { admission_id: 'head-2', status: 'unknown', user: 'running again', detached_hold: EXPIRED_HOLD },
    { admission_id: 'later-2', status: 'queued', user: 'second follow-up' }
  ])
  slot.rerender()
  expect(screen.getByRole('button', { name: en.composer.workerCheckAgain })).toBeTruthy()
  expect(screen.getByText('second follow-up')).toBeTruthy()
})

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

it('Steer on the collapsed queue asks the authority to steer the visible admission once', async () => {
  reconcilePendingSubmissions('stored', [
    { admission_id: 'adm-1', status: 'queued', user: 'later please', controls: ['steer', 'replace'] },
    { admission_id: 'adm-2', status: 'queued', user: 'another follow-up', controls: ['steer', 'replace'] }
  ])
  const request = vi.fn(async () => ({ admission_id: 'adm-1', status: 'terminal', outcome: 'steered' }))
  const inputs = renderSlot(request)

  const disclosure = screen.getByRole('button', { name: /queued/i })
  expect(disclosure.getAttribute('aria-expanded')).toBe('false')
  await screen.findByText('later please')
  expect(screen.queryByText('another follow-up')).toBeNull()
  const steer = screen.getByRole('button', { name: en.composer.queueSteer })
  fireEvent.click(steer)

  await vi.waitFor(() =>
    expect(request).toHaveBeenCalledExactlyOnceWith('prompt.steer_queued', {
      session_id: 'runtime-1',
      admission_id: 'adm-1'
    })
  )
  expect(disclosure.getAttribute('aria-expanded')).toBe('false')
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
