import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { $subagentsBySession, upsertSubagent } from '@/store/subagents'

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
})

it('shows live work only from the composer session and keeps it hidden after collapse and progress', () => {
  for (let i = 0; i < 5; i++) {
    upsertSubagent('owner', { subagent_id: `child-${i}`, goal: `Task ${i}`, status: i ? 'queued' : 'running' })
  }

  upsertSubagent('other-profile', { subagent_id: 'foreign', goal: 'Private foreign task' })
  upsertSubagent('owner', { subagent_id: 'child-0', text: 'Reading actual source' }, false, 'subagent.progress')

  const view = render(
    <MemoryRouter initialEntries={['/settings']}>
      <ComposerStatusStack queue={null} sessionId="owner" />
    </MemoryRouter>
  )

  expect(screen.queryByText('Task 0')).toBeNull()
  expect(screen.queryByText('Private foreign task')).toBeNull()
  const header = screen.getByRole('button', { name: /5 Subagents/ })
  fireEvent.click(header)
  expect(screen.getByText('Task 0')).toBeTruthy()
  expect(screen.getByText('Reading actual source')).toBeTruthy()
  fireEvent.click(header)
  expect(screen.queryByText('Task 0')).toBeNull()
  expect(screen.queryByText('Task 4')).toBeNull()
  expect(header.getAttribute('aria-expanded')).toBe('false')
  act(() => upsertSubagent('owner', { subagent_id: 'child-0', text: 'More progress' }, false, 'subagent.progress'))
  expect(screen.queryByText('Task 0')).toBeNull()
  fireEvent.click(header)
  expect(screen.getByText('Task 0')).toBeTruthy()
  expect(screen.getByText('Task 4')).toBeTruthy()
  expect(screen.getByText('More progress')).toBeTruthy()
  view.rerender(
    <MemoryRouter initialEntries={['/settings']}>
      <ComposerStatusStack queue={null} sessionId="empty" />
    </MemoryRouter>
  )
  expect(screen.queryByText('Task 0')).toBeNull()
})

it('shows the current route of each live child alongside its activity', () => {
  upsertSubagent('owner', { subagent_id: 'review', goal: 'Review plan', model: 'anthropic/claude-opus-5-5' })
  upsertSubagent('owner', { subagent_id: 'check', goal: 'Check tests', model: 'gpt-5' })
  render(
    <MemoryRouter initialEntries={['/settings']}>
      <ComposerStatusStack queue={null} sessionId="owner" />
    </MemoryRouter>
  )

  fireEvent.click(screen.getByRole('button', { name: /2 Subagents/ }))
  expect(screen.getByRole('button', { name: /Review plan.*Opus 5.5/ })).toBeTruthy()
  act(() =>
    upsertSubagent(
      'owner',
      {
        subagent_id: 'review',
        model: 'deepseek/deepseek-v4-flash',
        provider: 'custom:review',
        text: 'Reading plan'
      },
      false,
      'subagent.progress'
    )
  )

  expect(
    screen.getByRole('button', { name: /Review plan.*DeepSeek V4 Flash.*custom:review.*Reading plan/ })
  ).toBeTruthy()
  expect(screen.getByRole('button', { name: /Check tests.*GPT-5/ })).toBeTruthy()
  expect(screen.queryByText(/Opus 5.5/)).toBeNull()
})

it('collapses a single worker and its selected detail using the caret, preserving the steering draft', () => {
  upsertSubagent('owner', { subagent_id: 'child', goal: 'Single task' })

  const view = render(
    <MemoryRouter initialEntries={['/settings']}>
      <ComposerStatusStack queue={null} sessionId="owner" />
    </MemoryRouter>
  )

  fireEvent.click(screen.getByRole('button', { name: /1 Subagent/ }))
  fireEvent.click(screen.getByRole('button', { name: /Single task/ }))
  expect(view.container.querySelector('[data-slot="composer-subagent-detail"]')).toBeTruthy()
  const draft = screen.getByRole('textbox')
  fireEvent.change(draft, { target: { value: 'Keep this draft' } })
  const header = screen.getByRole('button', { name: /1 Subagent/ })
  fireEvent.click(header.firstElementChild!)
  expect(screen.queryByText('Single task')).toBeNull()
  expect(view.container.querySelector('[data-slot="composer-subagent-detail"]')).toBeNull()
  expect(header.getAttribute('aria-expanded')).toBe('false')
  fireEvent.click(header)
  expect(view.container.querySelector('[data-slot="composer-subagent-detail"]')).toBeTruthy()
  expect((screen.getByRole('textbox') as HTMLInputElement).value).toBe('Keep this draft')
})

it('retires the live frame only after every child settles, without depending on the parent busy state', () => {
  upsertSubagent('owner', { subagent_id: 'child', goal: 'Live task' })
  render(
    <MemoryRouter initialEntries={['/settings']}>
      <ComposerStatusStack queue={null} sessionId="owner" />
    </MemoryRouter>
  )
  fireEvent.click(screen.getByRole('button', { name: /1 Subagent/ }))
  expect(screen.getByText('Live task')).toBeTruthy()
  act(() => upsertSubagent('owner', { subagent_id: 'child', status: 'completed' }, false, 'subagent.complete'))
  expect(screen.queryByText('Live task')).toBeNull()
})

it('reveals a truncated subagent goal on hover without disturbing the row', () => {
  vi.useFakeTimers()

  try {
    const goal = 'A subagent goal long enough that the composer rail has to ellipsize it'

    upsertSubagent('owner', { goal, status: 'running', subagent_id: 'child-long' })

    render(
      <MemoryRouter initialEntries={['/settings']}>
        <ComposerStatusStack queue={null} sessionId="owner" />
      </MemoryRouter>
    )

    fireEvent.click(screen.getByRole('button', { name: /1 Subagent/ }))

    const goalEl = screen.getByText(goal)

    Object.defineProperty(goalEl, 'scrollWidth', { configurable: true, value: 520 })
    Object.defineProperty(goalEl, 'clientWidth', { configurable: true, value: 180 })

    act(() => {
      fireEvent.pointerEnter(goalEl)
      vi.advanceTimersByTime(400)
    })

    expect(screen.getByRole('tooltip').textContent).toContain(goal)

    // The row is still the activation target under the title's tip.
    fireEvent.click(goalEl)
    expect(screen.getByRole('textbox')).toBeTruthy()
  } finally {
    vi.useRealTimers()
  }
})
