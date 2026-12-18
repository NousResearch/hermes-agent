// @vitest-environment jsdom
import { JsonRpcGatewayError } from '@hermes/shared'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'

import type { RankView } from './goal-priority'
import { GoalPrioritySection } from './goal-priority-section'

const request = vi.hoisted(() => vi.fn())

vi.mock('@/store/gateway', async original => ({
  ...(await original<Record<string, unknown>>()),
  $gateway: { get: () => ({ request }) }
}))

vi.mock('@/store/session-states', async original => ({
  ...(await original<Record<string, unknown>>()),
  requestForOwnedSession: (_id: string, _fallback: unknown, method: string, params: unknown) => request(method, params)
}))

const row = (id: string, title: string, status = 'active') => ({ id, revision: 1, status, title })

const loaded: RankView = {
  goals: [
    row('g-ship', 'Ship v2'),
    row('g-old', 'Old plan', 'retired'),
    row('g-docs', 'Write docs'),
    row('g-tax', 'File taxes')
  ],
  parent_id: null,
  parent_title: ''
}

const titles = () =>
  [...window.document.querySelectorAll('[data-goal-rank]')].map(
    el => el.querySelector('[data-goal-title]')?.textContent
  )

async function mount() {
  render(
    <I18nProvider configClient={null} initialLocale="en">
      <GoalPrioritySection linkedGoalIds={['g-tax']} storedSessionId="chat-taxes" />
    </I18nProvider>
  )
  await screen.findByText('File taxes')
}

function deferred<T>() {
  let reject!: (error: unknown) => void
  let resolve!: (value: T) => void
  const promise = new Promise<T>((ok, fail) => {
    resolve = ok
    reject = fail
  })

  return { promise, reject, resolve }
}

afterEach(() => {
  cleanup()
  request.mockReset()
})

describe('GoalPrioritySection', () => {
  it('moves a low-activity goal to first from the keyboard, optimistically, carrying the order it saw', async () => {
    const move = deferred<RankView>()
    request.mockImplementation((method: string) =>
      method === 'goals.rank.read' ? Promise.resolve(loaded) : move.promise
    )
    await mount()

    const taxes = window.document.querySelector<HTMLElement>('[data-goal-rank="g-tax"]')!
    taxes.focus()
    await act(async () => {
      fireEvent.keyDown(taxes, { altKey: true, key: 'Home' })
    })

    expect(titles()).toEqual(['File taxes', 'Ship v2', 'Write docs'])
    expect(request).toHaveBeenCalledWith('goals.rank.move', {
      expect_order: ['g-ship', 'g-old', 'g-docs', 'g-tax'],
      goal_id: 'g-tax',
      position: 0
    })
    await act(async () => move.resolve({ ...loaded, goals: [loaded.goals[3], ...loaded.goals.slice(0, 3)] }))
    expect(titles()).toEqual(['File taxes', 'Ship v2', 'Write docs'])
    expect(window.document.activeElement?.getAttribute('data-goal-rank')).toBe('g-tax')
  })

  it('on a refused move paints the fresh group, keeping a title renamed in another process', async () => {
    const fresh: RankView = {
      ...loaded,
      goals: [row('g-ship', 'Ship v2'), row('g-docs', 'Write the v2 docs'), row('g-tax', 'File taxes')]
    }
    request.mockImplementation((method: string) =>
      method === 'goals.rank.read'
        ? Promise.resolve(loaded)
        : Promise.reject(new JsonRpcGatewayError('stale', { code: 4090, data: fresh }))
    )
    await mount()

    await act(async () => {
      fireEvent.keyDown(window.document.querySelector('[data-goal-rank="g-tax"]')!, { altKey: true, key: 'ArrowUp' })
    })

    await waitFor(() => expect(titles()).toEqual(['Ship v2', 'Write the v2 docs', 'File taxes']))
    expect(window.document.querySelector('[data-goal-priority-notice="reloaded"]')).not.toBeNull()
  })

  it('when the write and the reload both fail, puts the old order back over the rows held now', async () => {
    request.mockResolvedValueOnce(loaded).mockRejectedValue(new Error('offline'))
    await mount()

    await act(async () => {
      fireEvent.keyDown(window.document.querySelector('[data-goal-rank="g-docs"]')!, { altKey: true, key: 'ArrowDown' })
    })

    await waitFor(() => expect(window.document.querySelector('[data-goal-priority-notice="failed"]')).not.toBeNull())
    expect(titles()).toEqual(['Ship v2', 'Write docs', 'File taxes'])
  })
})
