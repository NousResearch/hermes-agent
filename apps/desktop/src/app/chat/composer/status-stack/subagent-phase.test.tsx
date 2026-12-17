import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { $subagentPhasesBySession } from '@/store/subagent-phases'
import {
  $subagentsBySession,
  pruneFinishedSessionSubagents,
  reconcileSubagentSnapshot,
  upsertSubagent
} from '@/store/subagents'

import { ComposerStatusStack } from './index'

vi.mock('@/lib/use-enter-animation', () => ({ useEnterAnimation: () => undefined }))

vi.stubGlobal(
  'ResizeObserver',
  class {
    disconnect() {}
    observe() {}
    unobserve() {}
  }
)

afterEach(() => {
  cleanup()
  $subagentsBySession.set({})
  $subagentPhasesBySession.set({})
})

// One delegate_task call: tasks 0-3 share the phase "Review" across two delivery groups
// (0 alone, 1-3 together); task 4 is unphased.
const child = (index: number, extra: Record<string, unknown> = {}) => ({
  delegation_id: 'deleg_1',
  goal: `Review part ${index}`,
  subagent_id: `sa-${index}`,
  task_count: 5,
  task_index: index,
  ...(index < 4 ? { phase: 'Review', phase_count: 4 } : {}),
  ...extra
})

it('counts one phase across delivery groups, and a replayed completion never counts twice', () => {
  upsertSubagent('owner', child(0, { status: 'running' }), true, 'subagent.start')
  upsertSubagent('owner', child(1, { status: 'running' }), true, 'subagent.start')
  upsertSubagent('owner', child(2, { status: 'queued' }), true, 'subagent.spawn_requested')
  upsertSubagent('owner', child(4, { goal: 'Unphased chore', status: 'running' }), true, 'subagent.start')

  const view = render(
    <MemoryRouter initialEntries={['/settings']}>
      <ComposerStatusStack queue={null} sessionId="owner" />
    </MemoryRouter>
  )
  fireEvent.click(screen.getByRole('button', { name: /4 Subagents/ }))
  const phaseLine = () => view.container.querySelector('[data-slot="composer-subagent-phase"]')?.textContent

  // Task 3 has not started: it is waiting, like queued task 2.
  expect(phaseLine()).toBe('Review · 0/4 done · 2 running · 2 waiting')
  expect(screen.getByText('Unphased chore')).toBeTruthy()

  // Task 0 (its own delivery group) finishes; the turn-end prune drops its row.
  act(() => upsertSubagent('owner', child(0, { status: 'completed' }), true, 'subagent.complete'))
  act(() => pruneFinishedSessionSubagents('owner'))
  expect(phaseLine()).toBe('Review · 1/4 done · 1 running · 2 waiting')

  // Reconnect: the roster snapshot is re-read and the gateway replays task 0's completion.
  act(() =>
    reconcileSubagentSnapshot('owner', [
      { ...child(1), status: 'running' },
      { ...child(2), status: 'queued' },
      { ...child(4), status: 'running' }
    ])
  )
  act(() => upsertSubagent('owner', child(0, { status: 'completed' }), true, 'subagent.complete'))
  act(() => upsertSubagent('owner', child(1, { status: 'completed' }), true, 'subagent.complete'))
  act(() => upsertSubagent('owner', child(1, { status: 'completed' }), true, 'subagent.complete'))
  expect(phaseLine()).toBe('Review · 2/4 done · 0 running · 2 waiting')
})
