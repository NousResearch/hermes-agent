import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { registry } from '@/contrib'
import {
  CHAT_HEADER_IDENTITY_AREA,
  type ChatHeaderIdentityContribution
} from '@/lib/chat-header-identity'
import { publishSimpleChatChipHost, simpleChatChipHostId } from '@/lib/simple-chat-chip-host'
import { $chatAgentChipCompact } from '@/store/chat-agent-chip'
import { $fleetRoster } from '@/store/fleet-roster'
import { previewInterfaceMode } from '@/store/interface-mode'
import { $profiles } from '@/store/profile'
import { $sessions } from '@/store/session'
import { $botChatScopes, $sessionTiles } from '@/store/session-states'
import { setPortalPreferred } from '@/store/shell-variant'

import { ChatIdentityChip } from './chat-identity-chip'

const compactTabsState = vi.hoisted(() => ({ value: false }))

vi.mock('@/components/pane-shell/tree/renderer/compact-chat-tabs', () => ({
  compactChatTabsNow: () => compactTabsState.value,
  useCompactChatTabs: () => compactTabsState.value
}))

const RESEARCH = {
  has_env: false,
  is_default: false,
  model: null,
  name: 'research',
  path: '/profiles/research',
  provider: null,
  skill_count: 0
}
const DEFAULT = { ...RESEARCH, is_default: true, name: 'default', path: '/profiles/default' }

function RouteProbe() {
  const { pathname, search } = useLocation()

  return <div data-testid="route">{pathname + search}</div>
}

function renderChip(props: { enabled?: boolean; sessionId: string; title?: string } = { sessionId: 'chat-1' }) {
  return render(
    <MemoryRouter initialEntries={['/chat']}>
      <RouteProbe />
      <ChatIdentityChip enabled={props.enabled ?? true} sessionId={props.sessionId} title={props.title ?? 'Chat'} />
    </MemoryRouter>
  )
}

const botIdentityContribution: ChatHeaderIdentityContribution = {
  resolve: ({ sessionId }) =>
    sessionId === 'hidden-bot-chat'
      ? {
          badge: <span data-testid="bot-badge" />,
          connectionId: 'beta',
          profile: 'ada',
          title: 'Ada Lovelace'
        }
      : null
}

describe('ChatIdentityChip', () => {
  let dispose: (() => void) | undefined

  const registerIdentity = (contribution: ChatHeaderIdentityContribution) => {
    dispose = registry.register({ area: CHAT_HEADER_IDENTITY_AREA, data: contribution, id: 'test:chip-identity' })
  }

  beforeEach(() => {
    compactTabsState.value = false
    setPortalPreferred(true)
    $chatAgentChipCompact.set(false)
    $fleetRoster.set(null)
    $profiles.set([DEFAULT, RESEARCH])
    $sessions.set([
      { connection_id: 'beta', id: 'chat-1', message_count: 4, profile: 'research', title: 'Research chat' } as never
    ])
    $botChatScopes.set({})
  })

  afterEach(() => {
    dispose?.()
    dispose = undefined
    cleanup()
    setPortalPreferred(false)
    compactTabsState.value = false
    $chatAgentChipCompact.set(false)
    $fleetRoster.set(null)
    $profiles.set([])
    $sessions.set([])
    $botChatScopes.set({})
  })

  it('renders the owning agent name and orb in the expanded default state', () => {
    const { container } = renderChip()

    const chip = screen.getByTestId('chat-agent-chip')
    expect(screen.getByText('research')).toBeTruthy()
    const orb = container.querySelector<HTMLElement>('[data-slot="agent-orb"]')
    expect(orb).toBeTruthy()
    expect(orb?.closest('[data-slot="chat-agent-chip-avatar"]')).toBeTruthy()
    expect(chip.hasAttribute('title')).toBe(false)
    expect(chip.hasAttribute('data-hermes-context-menu-trigger')).toBe(true)
    expect(chip.closest('header')).toBeNull()
  })

  it('stays hidden while the chat is empty', () => {
    renderChip({ enabled: false, sessionId: 'chat-1' })

    expect(screen.queryByTestId('chat-agent-chip')).toBeNull()
  })

  it('stays hidden for a single-agent non-bot setup', () => {
    $profiles.set([DEFAULT])
    renderChip()

    expect(screen.queryByTestId('chat-agent-chip')).toBeNull()
  })

  it('stays hidden for a session the list does not know (a canonical bot chat is the plugin’s)', () => {
    $sessions.set([])
    renderChip({ sessionId: 'hidden-bot-chat', title: 'Bot Chat' })

    expect(screen.queryByTestId('chat-agent-chip')).toBeNull()
  })

  it('is not rendered in the classic shell', () => {
    setPortalPreferred(false)
    renderChip()

    expect(screen.queryByTestId('chat-agent-chip')).toBeNull()
  })

  it('opens the owning agent’s Overview on left click', () => {
    renderChip()

    fireEvent.click(screen.getByTestId('chat-agent-chip'))

    expect(screen.getByTestId('route').textContent).toBe('/settings?agentProfile=research&connection=beta')
  })

  it('renders host and agent as two independent capsules with a dash between', () => {
    renderChip()

    const agent = screen.getByTestId('chat-agent-chip')
    const hostButton = screen.getByText('beta').closest('button')

    expect(hostButton).toBeTruthy()
    expect(hostButton?.getAttribute('data-slot')).toBe('chat-agent-chip-host')
    // Two separate buttons: the host capsule is not the agent capsule.
    expect(hostButton).not.toBe(agent)
    expect(agent.getAttribute('data-slot')).toBe('chat-agent-chip')
    expect(screen.getByText('-')).toBeTruthy()

    // Clicking the host capsule opens the Machines settings page, while the
    // agent capsule navigates to the agent's settings.
    fireEvent.click(hostButton as HTMLButtonElement)
    expect(screen.getByTestId('route').textContent).toBe('/settings?tab=gateway')
  })

  it('flips to the avatar-only state from the right-click menu and persists it across remounts', () => {
    const first = renderChip()

    fireEvent.contextMenu(screen.getByTestId('chat-agent-chip'))
    expect(screen.getByRole('menu')).toBeTruthy()
    expect(screen.getByRole('menuitem').textContent).toBe('Hide agent name')
    fireEvent.click(screen.getByRole('menuitem'))

    expect(screen.queryByText('research')).toBeNull()
    expect(screen.getByTestId('chat-agent-chip').getAttribute('data-compact')).toBe('true')
    expect(first.container.querySelector('[data-slot="agent-orb"]')).toBeTruthy()

    first.unmount()

    renderChip()

    expect(screen.queryByText('research')).toBeNull()
    expect(screen.getByTestId('chat-agent-chip').getAttribute('data-compact')).toBe('true')
  })

  it('shows the collapsed agent name in a themed tip on focus, never the native title', async () => {
    $chatAgentChipCompact.set(true)
    renderChip()

    const chip = screen.getByTestId('chat-agent-chip')
    expect(chip.hasAttribute('title')).toBe(false)

    fireEvent.pointerEnter(chip)
    fireEvent.pointerMove(chip, { pointerType: 'mouse' })

    await vi.waitFor(
      () => {
        // eslint-disable-next-line no-restricted-globals -- the tip portals on the live document
        const tip = document.querySelector<HTMLElement>('[data-slot="tooltip-content"]')
        expect(tip?.textContent).toBe('research')
      },
      { timeout: 2000 }
    )
  })

  it('keeps the collapsed tooltip from opening over the open menu', async () => {
    $chatAgentChipCompact.set(true)
    renderChip()

    const chip = screen.getByTestId('chat-agent-chip')
    fireEvent.contextMenu(chip)
    expect(await screen.findByRole('menu')).toBeTruthy()

    fireEvent.pointerEnter(chip)
    fireEvent.pointerMove(chip, { pointerType: 'mouse' })
    await new Promise(resolve => setTimeout(resolve, 300))

    // eslint-disable-next-line no-restricted-globals -- the tip portals on the live document
    expect(document.querySelector('[data-slot="tooltip-content"]')).toBeNull()
  })

  it('mounts into the Simple-mode band host on the left of the panel toggle', () => {
    const host = window.document.createElement('div')
    host.id = simpleChatChipHostId('window')
    host.dataset.slot = 'portal-simple-chip-host'
    window.document.body.append(host)
    const unpublish = publishSimpleChatChipHost(host.id, host)
    previewInterfaceMode('simple')

    try {
      renderChip()

      expect(within(host).getByTestId('chat-agent-chip')).toBeTruthy()
      expect(screen.getByTestId('chat-agent-chip').closest('.chat-agent-chip-anchor')?.getAttribute('data-placement')).toBe(
        'band'
      )
    } finally {
      previewInterfaceMode(null)
      unpublish()
      host.remove()
    }
  })

  it('docks into a Simple-mode band that mounts after the chip, and leaves it when the band goes (#168433)', async () => {
    previewInterfaceMode('simple')
    const host = window.document.createElement('div')
    host.id = simpleChatChipHostId('window')
    host.dataset.slot = 'portal-simple-chip-host'

    try {
      renderChip()
      expect(screen.getByTestId('chat-agent-chip').closest('.chat-agent-chip-anchor')?.getAttribute('data-placement')).toBe(
        'floating'
      )

      // The band comes back with the chat after a full page (Library, Market) stood it down.
      window.document.body.append(host)
      const unpublish = publishSimpleChatChipHost(host.id, host)
      expect(await within(host).findByTestId('chat-agent-chip')).toBeTruthy()

      unpublish()
      host.remove()
      await waitFor(() =>
        expect(screen.getByTestId('chat-agent-chip').closest('.chat-agent-chip-anchor')?.getAttribute('data-placement')).toBe(
          'floating'
        )
      )
    } finally {
      previewInterfaceMode(null)
      host.remove()
    }
  })

  it('leaves unrelated DOM changes unobserved while it waits on its Simple-mode band', async () => {
    const delivered = vi.fn()
    const Native = window.MutationObserver
    const noise: HTMLElement[] = []

    vi.stubGlobal(
      'MutationObserver',
      class extends Native {
        constructor(callback: MutationCallback) {
          super((records, observer) => {
            delivered()
            callback(records, observer)
          })
        }
      }
    )
    previewInterfaceMode('simple')

    try {
      renderChip()

      // A streamed block, a sidebar row, a toast: nothing to do with the band.
      for (let i = 0; i < 10; i += 1) {
        await act(async () => {
          noise.push(window.document.body.appendChild(window.document.createElement('p')))
          await Promise.resolve()
        })
      }

      expect(delivered).toHaveBeenCalledTimes(0)
    } finally {
      previewInterfaceMode(null)
      vi.unstubAllGlobals()
      noise.forEach(node => node.remove())
    }
  })

  it('returns to the expanded state from the collapsed menu', () => {
    $chatAgentChipCompact.set(true)
    renderChip()

    fireEvent.keyDown(screen.getByTestId('chat-agent-chip'), { key: 'F10', shiftKey: true })
    expect(screen.getByRole('menuitem').textContent).toBe('Show agent name')
    fireEvent.click(screen.getByRole('menuitem'))

    expect(screen.getByText('research')).toBeTruthy()
    expect(screen.getByTestId('chat-agent-chip').hasAttribute('data-compact')).toBe(false)
  })

  it('keeps the floating chip when the chat is not a bot-mode canonical tab', () => {
    $profiles.set([DEFAULT])
    // Canonical Bot Chats are hidden and never listed.
    $sessions.set([])

    const contribution: ChatHeaderIdentityContribution = {
      resolve: ({ sessionId }) =>
        sessionId === 'hidden-bot-chat'
          ? {
              badge: <span data-testid="bot-badge" />,
              connectionId: 'beta',
              profile: 'ada',
              title: 'Ada Lovelace'
            }
          : null
    }

    registerIdentity(contribution)

    renderChip({ sessionId: 'hidden-bot-chat', title: 'Bot Chat' })

    expect(screen.getByText('Ada Lovelace')).toBeTruthy()
    expect(screen.getByTestId('bot-badge').closest('[data-slot="chat-agent-chip-avatar"]')).toBeTruthy()

    fireEvent.click(screen.getByTestId('chat-agent-chip'))

    expect(screen.getByTestId('route').textContent).toBe('/settings?agentProfile=ada&connection=beta')
  })

  it('drops the floating chip for a bot-mode agent chat in Advanced mode', () => {
    $profiles.set([DEFAULT])
    $sessions.set([])
    $botChatScopes.set({
      'hidden-bot-chat': { workspaceMode: 'bots', workspaceOwnerKey: 'bot:ada', workspaceTabTitle: 'Bot Chat' } as never
    })
    registerIdentity(botIdentityContribution)
    previewInterfaceMode('advanced')

    try {
      renderChip({ sessionId: 'hidden-bot-chat', title: 'Bot Chat' })

      expect(screen.queryByTestId('chat-agent-chip')).toBeNull()
    } finally {
      previewInterfaceMode(null)
    }
  })

  it('drops the chip for a restored bot chat whose scope lives only on the tile', () => {
    $profiles.set([DEFAULT])
    $sessions.set([])
    $sessionTiles.set([
      { storedSessionId: 'hidden-bot-chat', workspaceMode: 'bots', workspaceOwnerKey: 'bot:ada', workspaceTabTitle: 'Bot Chat' }
    ])
    registerIdentity(botIdentityContribution)
    previewInterfaceMode('advanced')

    try {
      renderChip({ sessionId: 'hidden-bot-chat', title: 'Bot Chat' })

      expect(screen.queryByTestId('chat-agent-chip')).toBeNull()
    } finally {
      previewInterfaceMode(null)
      $sessionTiles.set([])
    }
  })

  it('keeps the floating chip when a narrow touch window uses the compact picker', () => {
    $profiles.set([DEFAULT])
    $sessions.set([])
    $botChatScopes.set({
      'hidden-bot-chat': { workspaceMode: 'bots', workspaceOwnerKey: 'bot:ada', workspaceTabTitle: 'Bot Chat' } as never
    })
    registerIdentity(botIdentityContribution)
    previewInterfaceMode('advanced')
    compactTabsState.value = true

    try {
      renderChip({ sessionId: 'hidden-bot-chat', title: 'Bot Chat' })

      expect(screen.getByTestId('chat-agent-chip')).toBeTruthy()
    } finally {
      compactTabsState.value = false
      previewInterfaceMode(null)
    }
  })

  it('keeps the Simple-mode band chip for a bot-mode agent chat', () => {
    $profiles.set([DEFAULT])
    $sessions.set([])
    $botChatScopes.set({
      'hidden-bot-chat': { workspaceMode: 'bots', workspaceOwnerKey: 'bot:ada', workspaceTabTitle: 'Bot Chat' } as never
    })
    registerIdentity(botIdentityContribution)

    const host = window.document.createElement('div')
    host.id = simpleChatChipHostId('window')
    host.dataset.slot = 'portal-simple-chip-host'
    window.document.body.append(host)
    const unpublish = publishSimpleChatChipHost(host.id, host)
    previewInterfaceMode('simple')

    try {
      renderChip({ sessionId: 'hidden-bot-chat', title: 'Bot Chat' })

      expect(within(host).getByTestId('chat-agent-chip')).toBeTruthy()
      expect(within(host).getByText('Ada Lovelace')).toBeTruthy()
    } finally {
      previewInterfaceMode(null)
      unpublish()
      host.remove()
    }
  })

  it('names a remote agent from the fleet roster', () => {
    $profiles.set([DEFAULT])
    $fleetRoster.set({
      agents: [
        { connectionId: 'beta', connectionKind: 'ssh', connectionLabel: 'Beta', handle: 'ada', profile: 'research' },
        { connectionId: 'beta', connectionKind: 'ssh', connectionLabel: 'Beta', handle: 'default', profile: 'default' }
      ],
      sources: [{ connectionId: 'beta', kind: 'ssh', label: 'Beta', reachable: true }]
    })

    renderChip()

    expect(screen.getByText('research')).toBeTruthy()
  })
})
