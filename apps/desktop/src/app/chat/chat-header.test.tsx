import { act, cleanup, render, screen } from '@testing-library/react'
import type * as React from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { resolveTogglePinRow } from '@/app/contrib/wiring-routing'
import { registry } from '@/contrib'
import { CHAT_HEADER_IDENTITY_AREA, type ChatHeaderIdentityContribution } from '@/lib/chat-header-identity'
import { $pinnedSessionIds } from '@/store/layout'
import { $profiles } from '@/store/profile'
import { $messagingSessions, $sessions, forgetSessionOwnerHintsForSession, setSessionOwnerHint } from '@/store/session'
import { sessionRowForOwner } from '@/store/session-row-owner'
import type { SessionInfo } from '@/types/hermes'

import { ChatHeader } from './chat-header'

const sessionActionsMenuProps = vi.hoisted(() => ({ current: null as null | Record<string, unknown> }))

vi.mock('./sidebar/session-actions-menu', async () => {
  const React = await import('react')

  return {
    SessionActionsMenu: ({ children, ...props }: { children: React.ReactNode } & Record<string, unknown>) => {
      sessionActionsMenuProps.current = props

      return React.createElement('div', { 'data-testid': 'session-actions-menu' }, children)
    }
  }
})

const BOT_SESSION = { id: 'bot-session', message_count: 9, title: 'Bot Chat' } as never
const PLAIN_SESSION = { id: 'plain-session', message_count: 4, title: 'Quarterly planning notes' } as never

function renderHeader(selectedSessionId: null | string, activeSessionId: null | string = 'runtime-1') {
  return render(
    <ChatHeader
      activeSessionId={activeSessionId}
      isRoutedSessionView={false}
      onDeleteSelectedSession={vi.fn()}
      onToggleSelectedPin={vi.fn()}
      selectedSessionId={selectedSessionId}
    />
  )
}

describe('ChatHeader identity slot', () => {
  let dispose: (() => void) | undefined

  beforeEach(() => {
    sessionActionsMenuProps.current = null
    $pinnedSessionIds.set([])
    $profiles.set([])
    $sessions.set([])
    $messagingSessions.set([])
  })

  afterEach(() => {
    dispose?.()
    dispose = undefined
    cleanup()
    forgetSessionOwnerHintsForSession('shared-id')
    forgetSessionOwnerHintsForSession('msg-chat')
    $sessions.set([])
    $messagingSessions.set([])
    $profiles.set([])
  })

  it('offers Unpin for a server-flag-only pin the local set never adopted', () => {
    $sessions.set([{ id: 'plain-session', message_count: 4, pinned: true, title: 'Quarterly planning notes' } as never])

    renderHeader('plain-session')

    expect(sessionActionsMenuProps.current?.pinned).toBe(true)
  })

  it('hands the open chat row to the pin toggle', () => {
    const onToggleSelectedPin = vi.fn()
    $sessions.set([PLAIN_SESSION])

    render(
      <ChatHeader
        activeSessionId="runtime-1"
        isRoutedSessionView={false}
        onDeleteSelectedSession={vi.fn()}
        onToggleSelectedPin={onToggleSelectedPin}
        selectedSessionId="plain-session"
      />
    )

    const onPin = sessionActionsMenuProps.current?.onPin as undefined | (() => void)
    onPin?.()

    expect(onToggleSelectedPin).toHaveBeenCalledWith(PLAIN_SESSION)
  })

  it("reads and toggles the open chat's pin, never an earlier same-id copy on another connection", () => {
    // A connection that shares an id (a copied or transferred session) lists its row first; the
    // header must resolve the row through the open chat's owner, or it offers Unpin for this
    // chat's pin and sends `pinned: false` to the other one (#148392).
    const remoteCopy = {
      connection_id: 'gateway-b',
      id: 'shared-id',
      message_count: 2,
      pinned: true,
      profile: 'default',
      title: 'Remote copy'
    } as never
    const openChat = {
      connection_id: 'local',
      id: 'shared-id',
      message_count: 7,
      pinned: false,
      profile: 'work',
      title: 'My copy'
    } as never
    const onTogglePin = vi.fn()

    $sessions.set([remoteCopy, openChat])
    setSessionOwnerHint('shared-id', { connectionId: 'local', profile: 'work' })

    render(
      <ChatHeader
        activeSessionId="runtime-1"
        isRoutedSessionView={false}
        onDeleteSelectedSession={vi.fn()}
        onToggleSelectedPin={onTogglePin}
        selectedSessionId="shared-id"
      />
    )

    expect(sessionActionsMenuProps.current?.pinned).toBe(false)

    const onPin = sessionActionsMenuProps.current?.onPin as undefined | (() => void)
    onPin?.()

    expect(onTogglePin).toHaveBeenCalledWith(openChat)
    expect(onTogglePin).not.toHaveBeenCalledWith(remoteCopy)
  })

  it('opens the titlebar menu as a tab surface, so it never offers Open in new tab', () => {
    $sessions.set([PLAIN_SESSION])

    renderHeader('plain-session')

    // The active chat IS a tab: the shared menu omits "Open in new tab" for this surface.
    expect(sessionActionsMenuProps.current?.surface).toBe('tab')
  })

  it('rechecks the open chat on click and never falls back to a pinned twin', () => {
    // The open chat is recorded on `local::work` but its row has not loaded; only an earlier
    // connection's pinned same-id copy is listed. The menu offers Pin, and an id-only lookup here
    // would hand that copy to the toggle and unpin it (#148392).
    const remote = { connection_id: 'b', id: 'shared-id', message_count: 1, pinned: true, profile: 'work' } as never
    const local = { connection_id: 'local', id: 'shared-id', message_count: 2, pinned: false, profile: 'work' } as never
    const toggle = vi.fn((row?: SessionInfo) =>
      resolveTogglePinRow({ row, sessionId: 'shared-id', sessionRowForOwner })
    )

    $sessions.set([remote])
    setSessionOwnerHint('shared-id', { connectionId: 'local', profile: 'work' })
    render(
      <ChatHeader
        activeSessionId="runtime-1"
        isRoutedSessionView={false}
        onDeleteSelectedSession={vi.fn()}
        onToggleSelectedPin={toggle}
        selectedSessionId="shared-id"
      />
    )

    expect(sessionActionsMenuProps.current?.pinned).toBe(false)
    const click = () => (sessionActionsMenuProps.current?.onPin as undefined | (() => void))?.()
    click()
    expect(toggle).not.toHaveReturnedWith(remote)

    // Once the open chat's own row arrives, the same click toggles it — never the twin.
    act(() => $sessions.set([remote, local]))
    click()
    expect(toggle).toHaveReturnedWith(local)
  })

  it('follows a remote messaging row’s pin so the menu flips from Unpin to Pin', () => {
    // A messaging chat is listed in `$messagingSessions` only. A successful unpin repaints that
    // slice, and the header has to hear it or the menu keeps offering Unpin and sends a second
    // unpin instead of a pin.
    const messaging = {
      connection_id: 'gateway-b',
      id: 'msg-chat',
      message_count: 3,
      pinned: true,
      profile: 'default',
      source: 'telegram'
    } as never

    $messagingSessions.set([messaging])
    setSessionOwnerHint('msg-chat', { connectionId: 'gateway-b', profile: 'default' })
    renderHeader('msg-chat')

    expect(sessionActionsMenuProps.current?.pinned).toBe(true)

    act(() => $messagingSessions.set([{ ...(messaging as object), pinned: false } as never]))

    expect(sessionActionsMenuProps.current?.pinned).toBe(false)
  })

  it('replaces a claimed generic title with the contributed name and badge', () => {
    const contribution: ChatHeaderIdentityContribution = {
      resolve: ({ sessionId }) =>
        sessionId === 'bot-session'
          ? {
              badge: <span data-testid="bot-badge">A</span>,
              title: 'Ada Lovelace'
            }
          : null
    }

    dispose = registry.register({ area: CHAT_HEADER_IDENTITY_AREA, data: contribution, id: 'test:bot-identity' })
    $sessions.set([BOT_SESSION])

    renderHeader('bot-session')

    expect(screen.getByText('Ada Lovelace')).toBeTruthy()
    expect(screen.getByTestId('bot-badge')).toBeTruthy()
    expect(screen.queryByText('Bot Chat')).toBeNull()
  })

  it('leaves a non-bot chat title untouched when every contribution declines', () => {
    dispose = registry.register({
      area: CHAT_HEADER_IDENTITY_AREA,
      data: { resolve: () => null } satisfies ChatHeaderIdentityContribution,
      id: 'test:declining-identity'
    })
    $sessions.set([PLAIN_SESSION])

    renderHeader('plain-session')

    expect(screen.getByText('Quarterly planning notes')).toBeTruthy()
    expect(screen.queryByTestId('bot-badge')).toBeNull()
  })

  it('keeps other plugin subscriptions alive when one disposer throws', () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const disposedCleanly = vi.fn()
    const disposeThrowing = registry.register({
      area: CHAT_HEADER_IDENTITY_AREA,
      data: {
        resolve: () => null,
        subscribe: () => () => {
          throw new Error('broken plugin cleanup')
        }
      } satisfies ChatHeaderIdentityContribution,
      id: 'test:throwing-identity'
    })
    const disposeClean = registry.register({
      area: CHAT_HEADER_IDENTITY_AREA,
      data: {
        resolve: () => null,
        subscribe: () => disposedCleanly
      } satisfies ChatHeaderIdentityContribution,
      id: 'test:clean-identity'
    })

    $sessions.set([PLAIN_SESSION])
    const { unmount } = renderHeader('plain-session')

    unmount()

    expect(disposedCleanly).toHaveBeenCalledTimes(1)
    expect(warn).toHaveBeenCalled()

    disposeThrowing()
    disposeClean()
    warn.mockRestore()
  })

  it('follows the selected session when switching between owned chats', () => {
    const names: Record<string, string> = { 'first-chat': 'First Bot', 'second-chat': 'Second Bot' }
    dispose = registry.register({
      area: CHAT_HEADER_IDENTITY_AREA,
      data: {
        resolve: ({ sessionId }) => (names[sessionId] ? { title: names[sessionId] } : null)
      } satisfies ChatHeaderIdentityContribution,
      id: 'test:switching-identity'
    })
    $sessions.set([
      { id: 'first-chat', message_count: 2, title: 'Bot Chat' } as never,
      { id: 'second-chat', message_count: 7, title: 'Bot Chat' } as never
    ])

    const { rerender } = renderHeader('first-chat')

    expect(screen.getByText('First Bot')).toBeTruthy()

    act(() => {
      rerender(
        <ChatHeader
          activeSessionId="runtime-2"
          isRoutedSessionView={false}
          onDeleteSelectedSession={vi.fn()}
          onToggleSelectedPin={vi.fn()}
          selectedSessionId="second-chat"
        />
      )
    })

    expect(screen.getByText('Second Bot')).toBeTruthy()
    expect(screen.queryByText('First Bot')).toBeNull()
  })
})
