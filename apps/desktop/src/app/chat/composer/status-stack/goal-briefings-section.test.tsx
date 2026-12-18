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

function renderSection(onOpened = vi.fn()) {
  render(
    <I18nProvider configClient={null} initialLocale="en">
      <GoalBriefingsSection goal={goal} onOpened={onOpened} storedSessionId="chat-a" />
    </I18nProvider>
  )

  return onOpened
}

afterEach(() => {
  cleanup()
  request.mockReset()
})

describe('GoalBriefingsSection', () => {
  it('resumes the last-read briefing and says when the backend fell through to the next one', async () => {
    request.mockResolvedValue({
      fell_through: true,
      goal_id: 'g-launch',
      label: 'week2.md',
      opened_at: 9,
      ref: 'report:/r/week2.md',
      text: 'week two notes'
    })
    const onOpened = renderSection()

    fireEvent.click(screen.getByText('Resume week1.md'))

    await waitFor(() => expect(screen.getByText('week two notes')).toBeTruthy())
    expect(request).toHaveBeenCalledWith('goals.brief.open', {
      goal_id: 'g-launch',
      preferred: 'report:/r/week1.md',
      session_id: 'chat-a'
    })
    expect(screen.getByText(/is gone, so the next one for Launch opened/)).toBeTruthy()
    expect(onOpened).toHaveBeenCalled()
  })

  it('shows a refused open inline and opens no viewer', async () => {
    request.mockRejectedValue(new Error('Could not open week2.md: Permission denied.'))
    renderSection()

    fireEvent.click(screen.getByLabelText('Open week2.md'))

    await waitFor(() =>
      expect(screen.getByText('Could not open week2.md: Permission denied. Nothing was marked as read.')).toBeTruthy()
    )
    expect(screen.queryByRole('dialog')).toBeNull()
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
