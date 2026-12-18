// @vitest-environment jsdom
import { JSON_RPC_METHOD_NOT_FOUND, JsonRpcGatewayError } from '@hermes/shared'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'

import { fetchGoalBriefings, type GoalBriefings } from './goal-briefings'
import { GoalBriefingsSection } from './goal-briefings-section'

const request = vi.hoisted(() => vi.fn())

vi.mock('@/store/gateway', async original => ({
  ...(await original<Record<string, unknown>>()),
  $gateway: { get: () => ({ request }) }
}))

vi.mock('@/store/session-states', async original => ({
  ...(await original<Record<string, unknown>>()),
  requestForOwnedSession: (_id: string, _fallback: unknown, method: string, params: unknown) => request(method, params)
}))

const goal: GoalBriefings = {
  briefings: [
    { available: false, label: 'week1.md', linked_at: 1, opened_at: 5, ref: 'report:/r/week1.md' },
    { available: true, label: 'week2.md', linked_at: 2, opened_at: null, ref: 'report:/r/week2.md' }
  ],
  id: 'g-launch',
  resume: 'report:/r/week1.md',
  status: 'active',
  title: 'Launch'
}

function section(storedSessionId: string, onOpened: () => void) {
  return (
    <I18nProvider configClient={null} initialLocale="en">
      <GoalBriefingsSection goal={goal} key={storedSessionId} onOpened={onOpened} storedSessionId={storedSessionId} />
    </I18nProvider>
  )
}

function renderSection(onOpened = vi.fn()) {
  render(section('chat-a', onOpened))

  return onOpened
}

const opened = {
  fell_through: true,
  goal_id: 'g-launch',
  label: 'week2.md',
  receipt: 'r-1',
  ref: 'report:/r/week2.md',
  text: 'week two notes'
}

function deferred<T>() {
  let resolve!: (value: T) => void
  const promise = new Promise<T>(r => (resolve = r))

  return { promise, resolve }
}

const methods = () => request.mock.calls.map(call => call[0])

afterEach(() => {
  cleanup()
  request.mockReset()
})

describe('GoalBriefingsSection', () => {
  it('confirms the read only after the viewer shows the text, and says when it fell through', async () => {
    request.mockImplementation((method: string) =>
      Promise.resolve(method === 'goals.brief.open' ? opened : { goal_id: 'g-launch', opened_at: 9, ref: opened.ref })
    )
    const onOpened = renderSection()

    fireEvent.click(screen.getByText('Resume week1.md'))

    await waitFor(() => expect(screen.getByText('week two notes')).toBeTruthy())
    expect(request).toHaveBeenCalledWith('goals.brief.open', {
      goal_id: 'g-launch',
      preferred: 'report:/r/week1.md',
      session_id: 'chat-a'
    })
    expect(screen.getByText(/is gone, so the next one for Launch opened/)).toBeTruthy()
    await waitFor(() =>
      expect(request).toHaveBeenCalledWith('goals.brief.confirm', {
        goal_id: 'g-launch',
        receipt: 'r-1',
        session_id: 'chat-a'
      })
    )
    await waitFor(() => expect(onOpened).toHaveBeenCalled())
    expect(methods()).toEqual(['goals.brief.open', 'goals.brief.confirm'])
  })

  it('never confirms a reply that lands after the chat changed or the section went away', async () => {
    for (const leave of ['switch', 'unmount'] as const) {
      request.mockReset()
      const reply = deferred<typeof opened>()
      request.mockImplementation(() => reply.promise)
      const view = render(section('chat-a', vi.fn()))

      fireEvent.click(screen.getByLabelText('Open week2.md'))

      if (leave === 'switch') {
        view.rerender(section('chat-b', vi.fn()))
      } else {
        view.unmount()
      }

      reply.resolve(opened)
      await new Promise(r => setTimeout(r, 50))
      expect(screen.queryByText('week two notes')).toBeNull()
      expect(methods()).toEqual(['goals.brief.open'])
      cleanup()
    }
  })

  it('shows a refused open inline and opens no viewer', async () => {
    request.mockRejectedValue(new Error('Could not open week2.md: Permission denied.'))
    renderSection()

    fireEvent.click(screen.getByLabelText('Open week2.md'))

    await waitFor(() =>
      expect(screen.getByText('Could not open week2.md: Permission denied. Nothing was marked as read.')).toBeTruthy()
    )
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(methods()).toEqual(['goals.brief.open'])
  })
})

describe('fetchGoalBriefings', () => {
  it('reads an older backend without the method as no briefings', async () => {
    request.mockRejectedValue(
      new JsonRpcGatewayError('unknown method: goals.briefings', { code: JSON_RPC_METHOD_NOT_FOUND })
    )

    await expect(fetchGoalBriefings('chat-a')).resolves.toEqual([])
  })
})
