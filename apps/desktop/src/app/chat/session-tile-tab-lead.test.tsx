// @vitest-environment jsdom
import { cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as ChatAgentTab from '@/components/chat-agent-tab'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $sessions, $unreadFinishedSessionIds } from '@/store/session'
import { clearAllSessionStates, publishSessionState } from '@/store/session-states'
import { setPortalPreferred } from '@/store/shell-variant'
import { makeCwdSession } from '@/test/session-info'
import type { SessionInfo } from '@/types/hermes'

import { SessionTileTabLead } from './session-tile'

const botChat = vi.hoisted(() => ({ canonical: false }))

vi.mock('@/components/chat-agent-tab', async importOriginal => {
  const actual = await importOriginal<typeof ChatAgentTab>()

  return {
    ...actual,
    BotChatTabLead: () => <span data-testid="bot-chat-tab-lead" />,
    useCanonicalBotChatSession: () => botChat.canonical
  }
})

const row = (id: string): SessionInfo =>
  makeCwdSession('/repo', { connection_id: 'studio', id, profile: 'default', title: id })

function renderLead(storedSessionId: string) {
  return render(<SessionTileTabLead storedSessionId={storedSessionId} />)
}

beforeEach(() => {
  clearAllSessionStates()
  botChat.canonical = false
  setPortalPreferred(true)
  $sessions.set([])
  $unreadFinishedSessionIds.set([])
})

afterEach(() => {
  cleanup()
  clearAllSessionStates()
  setPortalPreferred(false)
  $sessions.set([])
  $unreadFinishedSessionIds.set([])
})

describe('the session tile tab lead', () => {
  it('leaves an idle Portal tab unmarked so the strip stays quiet', () => {
    $sessions.set([row('stored-idle')])

    const { container } = renderLead('stored-idle')

    expect(container.querySelector('.portal-row-mark')).toBeNull()
    expect(container.querySelector('[role="img"]')).toBeNull()
  })

  it('keeps its live dot centered and exposes the session state to screen readers', () => {
    $sessions.set([row('stored-working')])
    publishSessionState('runtime-working', { ...createClientSessionState('stored-working'), busy: true })

    const { container, getByRole } = renderLead('stored-working')
    const mark = container.querySelector<HTMLElement>('.portal-row-mark')

    expect(mark?.dataset.state).toBe('working')
    expect(mark?.querySelector('[data-glyph="spinner"]')).not.toBeNull()
    // The tab, unlike a sidebar row, carries no separate spoken status.
    expect(getByRole('img', { name: 'Session running' })).toBeTruthy()
  })

  it('leads a Portal tab waiting on the user with the attention glyph', () => {
    $sessions.set([row('stored-waiting')])
    publishSessionState('runtime-waiting', {
      ...createClientSessionState('stored-waiting'),
      busy: true,
      needsInput: true
    })

    const { container, getByRole } = renderLead('stored-waiting')
    const mark = container.querySelector<HTMLElement>('.portal-row-mark')

    expect(mark?.dataset.state).toBe('needs-input')
    expect(mark?.querySelector('.portal-indicator-dot--attention')).not.toBeNull()
    expect(getByRole('img', { name: 'Needs your input' })).toBeTruthy()
  })

  it('leads a Portal tab whose turn finished unread with the unread dot', () => {
    $sessions.set([row('stored-unread')])
    $unreadFinishedSessionIds.set(['stored-unread'])

    const { container, getByRole } = renderLead('stored-unread')
    const mark = container.querySelector<HTMLElement>('.portal-row-mark')

    expect(mark?.dataset.state).toBe('unread')
    expect(mark?.querySelector('.portal-indicator-dot--unread')).not.toBeNull()
    expect(getByRole('img', { name: 'Finished — unread' })).toBeTruthy()
  })

  it('keeps a canonical Bot Chat’s own lead instead of a live mark', () => {
    botChat.canonical = true

    const { container, getByTestId } = renderLead('stored-bot')

    expect(getByTestId('bot-chat-tab-lead')).not.toBeNull()
    expect(container.querySelector('.portal-row-mark')).toBeNull()
  })

  it('keeps Classic’s status dot', () => {
    setPortalPreferred(false)
    $sessions.set([row('stored-classic')])
    publishSessionState('runtime-classic', { ...createClientSessionState('stored-classic'), busy: true })

    const { container } = renderLead('stored-classic')

    expect(container.querySelector('[role="status"]')).not.toBeNull()
    expect(container.querySelector('.portal-row-mark')).toBeNull()
  })
})
