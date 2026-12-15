// @vitest-environment jsdom
import { JSON_RPC_METHOD_NOT_FOUND, JsonRpcGatewayError } from '@hermes/shared'
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { $gatewayState } from '@/store/session'

import { fetchRelatedGoals, type RelatedGoal } from './related-chats'
import { RelatedChatsSection, useRelatedGoals } from './related-chats-section'

const openSession = vi.hoisted(() => vi.fn())
const request = vi.hoisted(() => vi.fn())

vi.mock('@/store/gateway', async original => ({
  ...(await original<Record<string, unknown>>()),
  $gateway: { get: () => ({ request }) }
}))

vi.mock('@/app/open-session', async original => ({
  ...(await original<Record<string, unknown>>()),
  openSession
}))

vi.mock('@/store/session-states', async original => ({
  ...(await original<Record<string, unknown>>()),
  knownOwnerForSession: () => ({
    connectionId: 'remote-1',
    profile: 'worker',
    targetProfile: 'w'
  }),
  requestForOwnedSession: (_id: string, _fallback: unknown, method: string, params: unknown) => request(method, params)
}))

const chat = (session_id: string, title: string, extra: Partial<RelatedGoal['chats'][number]> = {}) => ({
  available: true,
  current: false,
  linked_at: 1,
  profile: 'research',
  session_id,
  title,
  ...extra
})

const goal: RelatedGoal = {
  chats: [
    chat('chat-plan', 'Plan the Lisbon trip', { current: true }),
    chat('chat-hotels', 'Compare hotels'),
    chat('chat-flights', '', { available: false })
  ],
  id: 'g-lisbon',
  status: 'active',
  title: 'Lisbon in May'
}

function renderSection() {
  return render(
    <MemoryRouter>
      <I18nProvider configClient={null} initialLocale="en">
        <RelatedChatsSection goal={goal} storedSessionId="chat-plan" />
      </I18nProvider>
    </MemoryRouter>
  )
}

describe('RelatedChatsSection', () => {
  afterEach(() => {
    cleanup()
    openSession.mockReset()
    request.mockReset()
  })

  it("opens a linked chat by its exact id under the source chat's own owner route, alias kept", () => {
    renderSection()

    expect(screen.getByText('Related chats · Lisbon in May (2)')).toBeTruthy()
    fireEvent.click(screen.getByText('Compare hotels'))

    expect(openSession).toHaveBeenCalledTimes(1)
    const [id, , , scope] = openSession.mock.calls[0]
    expect(id).toBe('chat-hotels')
    expect(scope.ownerRoute).toEqual({
      connectionId: 'remote-1',
      profile: 'worker',
      targetProfile: 'w'
    })
  })

  it('marks a removed chat unavailable and never opens anything for it', () => {
    renderSection()

    const unavailable = screen.getByText('Unavailable')
    expect(unavailable.getAttribute('data-related-chat-unavailable')).toBe('chat-flights')
    fireEvent.click(unavailable)
    fireEvent.click(screen.getByText('Plan the Lisbon trip'))

    expect(openSession).not.toHaveBeenCalled()
  })
})

describe('related goals read', () => {
  afterEach(() => {
    cleanup()
    request.mockReset()
    $gatewayState.set('idle')
  })

  it('reads an older backend without goals.related as no goals, not a load error', async () => {
    request.mockRejectedValue(
      new JsonRpcGatewayError('unknown method: goals.related — not available on this Hermes backend', {
        code: JSON_RPC_METHOD_NOT_FOUND
      })
    )

    await expect(fetchRelatedGoals('chat-plan')).resolves.toEqual([])
  })

  it('re-reads after the gateway reconnects when the last read failed', async () => {
    $gatewayState.set('open')
    request.mockRejectedValueOnce(new Error('socket closed')).mockResolvedValue({ goals: [goal] })
    const { result } = renderHook(() => useRelatedGoals('chat-plan'))

    await waitFor(() => expect(result.current.error).toBe(true))
    act(() => $gatewayState.set('connecting'))
    act(() => $gatewayState.set('open'))

    await waitFor(() => expect(result.current).toMatchObject({ error: false, goals: [goal] }))
  })
})
