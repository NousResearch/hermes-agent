import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { SessionTabMenu } from '@/app/chat/session-tile'
import {
  $workspaceOwnerChats,
  $workspaceOwnerLabels,
  setWorkspaceOwnerChats,
  setWorkspaceOwnerLabel
} from '@/components/pane-shell/workspace-scope'
import { ActionsContextMenu } from '@/components/ui/actions-menu'
import { registry } from '@/contrib'
import { CHAT_HEADER_IDENTITY_AREA, type ChatHeaderIdentityContribution } from '@/lib/chat-header-identity'
import { $chatAgentChipCompact } from '@/store/chat-agent-chip'
import { previewInterfaceMode } from '@/store/interface-mode'
import { $botChatScopes, $sessionTiles } from '@/store/session-states'
import { setPortalPreferred } from '@/store/shell-variant'

import { BotChatTabLead, botChatTabMenuItems, isCanonicalBotChatSession } from './chat-agent-tab'

const compactTabsState = vi.hoisted(() => ({ value: false }))

vi.mock('@/components/pane-shell/tree/renderer/compact-chat-tabs', () => ({
  compactChatTabsNow: () => compactTabsState.value,
  useCompactChatTabs: () => compactTabsState.value
}))

const BOT = {
  badge: <span data-testid="bot-badge" />,
  connectionId: 'beta',
  profile: 'ada',
  title: 'Ada Lovelace'
}

const contribution: ChatHeaderIdentityContribution = {
  resolve: ({ sessionId }) => (sessionId === 'bot-chat' ? BOT : null)
}

function RouteProbe() {
  const { pathname, search } = useLocation()

  return <div data-testid="route">{pathname + search}</div>
}

function renderLead(sessionId = 'bot-chat') {
  return render(
    <MemoryRouter initialEntries={['/chat']}>
      <RouteProbe />
      <BotChatTabLead sessionId={sessionId} title="Bot Chat" />
    </MemoryRouter>
  )
}

describe('bot chat tab identity', () => {
  let dispose: (() => void) | undefined

  beforeEach(() => {
    compactTabsState.value = false
    setPortalPreferred(true)
    previewInterfaceMode('advanced')
    $chatAgentChipCompact.set(false)
    $botChatScopes.set({})
    $sessionTiles.set([])
    dispose = registry.register({ area: CHAT_HEADER_IDENTITY_AREA, data: contribution, id: 'test:bot-tab-identity' })
  })

  afterEach(() => {
    dispose?.()
    dispose = undefined
    cleanup()
    setPortalPreferred(false)
    previewInterfaceMode(null)
    compactTabsState.value = false
    $chatAgentChipCompact.set(false)
    $botChatScopes.set({})
    $sessionTiles.set([])
    $workspaceOwnerChats.set({})
    $workspaceOwnerLabels.set({})
  })

  it('renders the agent face as the tab lead with an accessible name and no native title', () => {
    $botChatScopes.set({
      'bot-chat': { workspaceMode: 'bots', workspaceOwnerKey: 'bot:ada', workspaceTabTitle: 'Bot Chat' }
    })

    renderLead()

    const avatar = screen.getByRole('button', { name: 'Ada Lovelace' })
    expect(avatar.getAttribute('data-slot')).toBe('chat-agent-tab-avatar')
    expect(avatar.hasAttribute('title')).toBe(false)
    expect(screen.getByTestId('bot-badge').closest('[data-slot="chat-agent-tab-avatar"]')).toBeTruthy()
  })

  it('gains the face when the roster loads after the tab was restored (#178649)', () => {
    dispose?.()
    let bot: null | typeof BOT = null
    let rosterChanged = () => {}

    dispose = registry.register({
      area: CHAT_HEADER_IDENTITY_AREA,
      data: {
        resolve: () => bot,
        subscribe: onChange => {
          rosterChanged = onChange

          return () => {}
        }
      } satisfies ChatHeaderIdentityContribution,
      id: 'test:bot-tab-identity'
    })
    $botChatScopes.set({
      'bot-chat': { workspaceMode: 'bots', workspaceOwnerKey: 'bot:ada', workspaceTabTitle: 'Bot Chat' }
    })

    renderLead()
    expect(screen.queryByRole('button', { name: 'Ada Lovelace' })).toBeNull()

    bot = BOT
    act(() => rosterChanged())
    expect(screen.getByRole('button', { name: 'Ada Lovelace' })).toBeTruthy()
  })

  it('opens the agent page from the face', () => {
    $botChatScopes.set({
      'bot-chat': { workspaceMode: 'bots', workspaceOwnerKey: 'bot:ada', workspaceTabTitle: 'Bot Chat' }
    })

    renderLead()
    fireEvent.click(screen.getByRole('button', { name: 'Ada Lovelace' }))

    expect(screen.getByTestId('route').textContent).toBe('/settings?agentProfile=ada&connection=beta')
  })

  it('shows the agent name in a themed tip, never the native title', async () => {
    $botChatScopes.set({
      'bot-chat': { workspaceMode: 'bots', workspaceOwnerKey: 'bot:ada', workspaceTabTitle: 'Bot Chat' }
    })

    renderLead()
    const avatar = screen.getByRole('button', { name: 'Ada Lovelace' })
    expect(avatar.hasAttribute('title')).toBe(false)

    fireEvent.pointerEnter(avatar)
    fireEvent.pointerMove(avatar, { pointerType: 'mouse' })

    await vi.waitFor(
      () => {
        const tip = window.document.querySelector<HTMLElement>('[data-slot="tooltip-content"]')
        expect(tip?.textContent).toBe('Ada Lovelace')
      },
      { timeout: 2000 }
    )
  })

  it('renders no face for a non-bot session tab', () => {
    renderLead('regular-chat')

    expect(screen.queryByRole('button', { name: 'Ada Lovelace' })).toBeNull()
    expect(window.document.querySelector('[data-slot="chat-agent-tab-avatar"]')).toBeNull()
  })

  it('recognizes a bot chat held as a session tile', () => {
    $sessionTiles.set([
      {
        storedSessionId: 'tile-bot',
        workspaceMode: 'bots',
        workspaceOwnerKey: 'bot:ada',
        workspaceTabTitle: 'Bot Chat'
      }
    ])

    expect(isCanonicalBotChatSession('tile-bot')).toBe(true)
    expect(isCanonicalBotChatSession('bot-chat')).toBe(false)
  })

  it('updates the face when the Bot Mode scope arrives after render', () => {
    renderLead()

    expect(screen.queryByRole('button', { name: 'Ada Lovelace' })).toBeNull()

    act(() => {
      $botChatScopes.set({
        'bot-chat': { workspaceMode: 'bots', workspaceOwnerKey: 'bot:ada', workspaceTabTitle: 'Bot Chat' }
      })
    })

    expect(screen.getByRole('button', { name: 'Ada Lovelace' })).toBeTruthy()
  })

  it('shows the face once the roster names the chat, whichever door opened it', () => {
    renderLead()
    expect(screen.queryByRole('button', { name: 'Ada Lovelace' })).toBeNull()

    act(() => {
      setWorkspaceOwnerLabel('bot:ada', 'Ada Lovelace')
      setWorkspaceOwnerChats('bot:ada', ['bot-chat'])
    })

    expect(screen.getByRole('button', { name: 'Ada Lovelace' })).toBeTruthy()
  })

  it('drops the face when the scope stops being a bot chat', () => {
    $botChatScopes.set({
      'bot-chat': { workspaceMode: 'bots', workspaceOwnerKey: 'bot:ada', workspaceTabTitle: 'Bot Chat' }
    })
    renderLead()

    expect(screen.getByRole('button', { name: 'Ada Lovelace' })).toBeTruthy()

    act(() => $botChatScopes.set({}))

    expect(screen.queryByRole('button', { name: 'Ada Lovelace' })).toBeNull()
  })

  it('toggles the compact tab class reactively', () => {
    $botChatScopes.set({
      'bot-chat': { workspaceMode: 'bots', workspaceOwnerKey: 'bot:ada', workspaceTabTitle: 'Bot Chat' }
    })
    $chatAgentChipCompact.set(true)
    renderLead()

    expect(screen.getByRole('button', { name: 'Ada Lovelace' }).getAttribute('data-compact')).toBe('true')

    act(() => $chatAgentChipCompact.set(false))

    expect(screen.getByRole('button', { name: 'Ada Lovelace' }).hasAttribute('data-compact')).toBe(false)
  })

  it('opens the tab menu from Shift+F10 and reaches Hide agent name', async () => {
    $botChatScopes.set({
      'bot-chat': { workspaceMode: 'bots', workspaceOwnerKey: 'bot:ada', workspaceTabTitle: 'Bot Chat' }
    })

    render(
      <SessionTabMenu
        extraItems={kit => botChatTabMenuItems(kit, 'bot-chat')}
        storedSessionId="bot-chat"
        tabPaneId="session-tile:bot-chat"
      >
        <button type="button">Tab</button>
      </SessionTabMenu>
    )

    const tab = screen.getByRole('button', { name: 'Tab' })
    tab.focus()
    fireEvent.keyDown(tab, { key: 'F10', shiftKey: true })

    expect(await screen.findByRole('menuitem', { name: 'Hide agent name' })).toBeTruthy()
  })

  it('offers no agent-name row while the compact picker replaces the tab strip', async () => {
    compactTabsState.value = true
    $botChatScopes.set({
      'bot-chat': { workspaceMode: 'bots', workspaceOwnerKey: 'bot:ada', workspaceTabTitle: 'Bot Chat' }
    })

    render(
      <ActionsContextMenu items={kit => botChatTabMenuItems(kit, 'bot-chat')}>
        <button type="button">Tab</button>
      </ActionsContextMenu>
    )

    fireEvent.contextMenu(screen.getByRole('button', { name: 'Tab' }))

    expect(await screen.findByRole('menu')).toBeTruthy()
    expect(screen.queryByRole('menuitem', { name: /agent name/i })).toBeNull()
  })

  it('adds Hide/Show agent name to a bot chat tab menu', async () => {
    $botChatScopes.set({
      'bot-chat': { workspaceMode: 'bots', workspaceOwnerKey: 'bot:ada', workspaceTabTitle: 'Bot Chat' }
    })

    render(
      <ActionsContextMenu items={kit => botChatTabMenuItems(kit, 'bot-chat')}>
        <button type="button">Tab</button>
      </ActionsContextMenu>
    )

    fireEvent.contextMenu(screen.getByRole('button', { name: 'Tab' }))
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Hide agent name' }))
    expect($chatAgentChipCompact.get()).toBe(true)

    fireEvent.contextMenu(screen.getByRole('button', { name: 'Tab' }))
    expect(await screen.findByRole('menuitem', { name: 'Show agent name' })).toBeTruthy()
  })

  it('adds no agent-name row to a non-bot tab menu', async () => {
    render(
      <ActionsContextMenu items={kit => botChatTabMenuItems(kit, 'regular-chat')}>
        <button type="button">Tab</button>
      </ActionsContextMenu>
    )

    fireEvent.contextMenu(screen.getByRole('button', { name: 'Tab' }))
    expect(await screen.findByRole('menu')).toBeTruthy()
    expect(screen.queryByRole('menuitem', { name: /agent name/i })).toBeNull()
  })
})
