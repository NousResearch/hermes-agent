// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'

import type { RelatedGoal } from './related-chats'
import { RelatedChatsSection } from './related-chats-section'

const openSession = vi.hoisted(() => vi.fn())

vi.mock('@/app/open-session', async original => ({
  ...(await original<Record<string, unknown>>()),
  openSession
}))

vi.mock('@/store/session-states', async original => ({
  ...(await original<Record<string, unknown>>()),
  knownOwnerForSession: () => ({ connectionId: 'local', profile: 'research' })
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
  })

  it('opens a linked chat by its exact id under the profile the link names', () => {
    renderSection()

    expect(screen.getByText('Related chats · Lisbon in May (2)')).toBeTruthy()
    fireEvent.click(screen.getByText('Compare hotels'))

    expect(openSession).toHaveBeenCalledTimes(1)
    const [id, , , scope] = openSession.mock.calls[0]
    expect(id).toBe('chat-hotels')
    expect(scope.ownerRoute).toMatchObject({
      connectionId: 'local',
      profile: 'research',
      targetProfile: 'research'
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
