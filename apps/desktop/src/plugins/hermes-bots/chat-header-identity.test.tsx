import { act, cleanup, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ChatHeader } from '@/app/chat/chat-header'
import { registry } from '@/contrib'
import { CHAT_HEADER_IDENTITY_AREA } from '@/lib/chat-header-identity'
import { $sessions } from '@/store/session'
import { $botChatScopes } from '@/store/session-states'
import { setPortalPreferred } from '@/store/shell-variant'

import { botChatHeaderIdentity, botChatHeaderIdentityContribution } from './chat-header-identity'
import { $botMeta, $lastRoster } from './data'
import type { RosterRow } from './types'

vi.mock('@/app/chat/sidebar/session-actions-menu', async () => {
  const React = await import('react')

  return {
    SessionActionsMenu: ({ children }: { children: React.ReactNode }) =>
      React.createElement('div', { 'data-testid': 'session-actions-menu' }, children)
  }
})

const ADA: RosterRow = {
  canonical_session: { id: 'session-ada', resolved_id: 'session-ada-tip' },
  name: 'ada',
  title: 'Ada Lovelace'
}
const BORIS: RosterRow = {
  canonical_session: { id: 'session-boris' },
  name: 'boris',
  title: 'Boris'
}

const ADA_SESSION = { id: 'session-ada-tip', message_count: 12, title: 'Bot Chat' } as never
const BORIS_SESSION = { id: 'session-boris', message_count: 3, title: 'Bot Chat' } as never
const SIDE_CHAT = { id: 'side-chat', message_count: 5, title: 'Plan the launch' } as never

function renderHeader(selectedSessionId: string) {
  return render(
    <ChatHeader
      activeSessionId={`runtime-${selectedSessionId}`}
      isRoutedSessionView={false}
      onDeleteSelectedSession={vi.fn()}
      onToggleSelectedPin={vi.fn()}
      selectedSessionId={selectedSessionId}
    />
  )
}

describe('bot chat header identity', () => {
  let dispose: (() => void) | undefined

  beforeEach(() => {
    setPortalPreferred(false)
    $botChatScopes.set({})
    $botMeta.set({})
    $lastRoster.set([ADA, BORIS])
    $sessions.set([ADA_SESSION, BORIS_SESSION, SIDE_CHAT])
    dispose = registry.register({
      area: CHAT_HEADER_IDENTITY_AREA,
      data: botChatHeaderIdentityContribution,
      id: 'hermes-bots:chat-header-identity',
      source: 'plugin:hermes-bots'
    })
  })

  afterEach(() => {
    dispose?.()
    dispose = undefined
    cleanup()
    setPortalPreferred(false)
    $botChatScopes.set({})
    $botMeta.set({})
    $lastRoster.set([])
    $sessions.set([])
  })

  it('shows the bot name and badge on a canonical bot chat that already has messages', () => {
    const { container } = renderHeader('session-ada-tip')

    expect(screen.getByText('Ada Lovelace')).toBeTruthy()
    expect(screen.queryByText('Bot Chat')).toBeNull()
    expect(container.querySelector('[data-bot-face="ada"]')).toBeTruthy()
  })

  it('leaves a regular chat header exactly as core rendered it', () => {
    const { container } = renderHeader('side-chat')

    expect(screen.getByText('Plan the launch')).toBeTruthy()
    expect(container.querySelector('[data-bot-face]')).toBeNull()
  })

  it('updates the identity when switching between two bots', () => {
    const { container, rerender } = renderHeader('session-ada-tip')

    expect(screen.getByText('Ada Lovelace')).toBeTruthy()

    act(() => {
      rerender(
        <ChatHeader
          activeSessionId="runtime-session-boris"
          isRoutedSessionView={false}
          onDeleteSelectedSession={vi.fn()}
          onToggleSelectedPin={vi.fn()}
          selectedSessionId="session-boris"
        />
      )
    })

    expect(screen.getByText('Boris')).toBeTruthy()
    expect(screen.queryByText('Ada Lovelace')).toBeNull()
    expect(container.querySelector('[data-bot-face="boris"]')).toBeTruthy()
  })

  it('resolves a hidden canonical bot chat without its row in $sessions', () => {
    // Canonical Bot Chats are `hidden` and never reach this list; the roster's
    // canonical_session is the identity, not the stored title.
    $sessions.set([])

    const identity = botChatHeaderIdentity({ sessionId: 'session-ada-tip', title: 'New session' })

    expect(identity?.title).toBe('Ada Lovelace')
  })

  it('resolves a hidden bot chat through the Bot Mode workspace scope', () => {
    $sessions.set([])
    $botChatScopes.set({
      'scoped-bot-chat': {
        workspaceMode: 'bots',
        workspaceOwnerKey: 'bot:ada',
        workspaceTabTitle: 'Bot Chat'
      }
    })

    const identity = botChatHeaderIdentity({ sessionId: 'scoped-bot-chat', title: 'New session' })

    expect(identity?.title).toBe('Ada Lovelace')
  })

  it('keeps a Bot Mode side-chat on its own title', () => {
    $sessions.set([])
    $botChatScopes.set({
      'side-chat-scope': { workspaceMode: 'bots', workspaceOwnerKey: 'bot:ada', workspaceTabTitle: 'Plan the launch' }
    })

    const identity = botChatHeaderIdentity({ sessionId: 'side-chat-scope', title: 'Plan the launch' })

    expect(identity).toBeNull()
  })

  it('paints the compact badge in the portal shell as the agent orb', () => {
    setPortalPreferred(true)
    const { container } = renderHeader('session-boris')

    expect(screen.getByText('Boris')).toBeTruthy()
    expect(container.querySelector('[data-slot="agent-orb"]')).toBeTruthy()
  })

  it('declines non-bot sessions and side-chats with their own titles', () => {
    expect(botChatHeaderIdentity({ sessionId: 'side-chat', title: 'Plan the launch' })).toBeNull()
    expect(botChatHeaderIdentity({ sessionId: 'not-a-bot-session', title: 'Bot Chat' })).toBeNull()
    expect(botChatHeaderIdentity({ sessionId: 'session-ada-tip', title: 'Bot Chat' })?.title).toBe('Ada Lovelace')
  })
})
