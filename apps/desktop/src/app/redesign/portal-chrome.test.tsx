import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { useEffect } from 'react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { $workspaceIsPage } from '@/app/routes'
import { StatusbarControls } from '@/app/shell/statusbar-controls'
import { allPaneIds, findGroupOfPane, group, type LayoutNode, split } from '@/components/pane-shell/tree/model'
import { $hiddenTreePanes, $layoutTree, isPaneVisible } from '@/components/pane-shell/tree/store'
import { en } from '@/i18n/en'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { OVERVIEW_PANE_ID } from '@/store/overview-pane'
import { $activeGatewayProfile, $profiles } from '@/store/profile'
import {
  $cronSessions,
  $messagingSessions,
  $selectedStoredSessionId,
  $sessions,
  $unlistedSessionOwnerRows
} from '@/store/session'
import { $sessionTiles } from '@/store/session-states'
import { $shellChoice } from '@/store/shell-variant'
import { $statusbarHiddenIds } from '@/store/statusbar-prefs'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'
import { makeSessionInfo } from '@/test/session-info'

import { $widthClass } from './breakpoints'
import { PortalAgentSettingsButton, PortalBandAgentSettings } from './portal-agent-settings'
import { PortalConversationHeader, usePortalConversation } from './portal-conversation-header'
import { PortalStatusMenu } from './portal-status-menu'

beforeEach(() => {
  stubResizeObserver()
  stubMenuDomApis()
  $shellChoice.set(null)
  $workspaceIsPage.set(false)
  $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
  $activeGatewayProfile.set('default')
  $profiles.set([{ name: 'default', is_default: true }] as typeof $profiles.value)
})

afterEach(() => {
  cleanup()
  $sessions.set([])
  $cronSessions.set([])
  $messagingSessions.set([])
  $unlistedSessionOwnerRows.set([])
  $sessionTiles.set([])
  $selectedStoredSessionId.set(null)
  $statusbarHiddenIds.set([])
  $apiRequestScope.set({ connectionId: null, profile: null })
  $primaryGatewayRoute.set({ connectionId: null, mode: null })
})

function Location() {
  return <output>{useLocation().search}</output>
}

it('opens the viewed tile’s agent settings, never the ambient agent', () => {
  $sessions.set([makeSessionInfo({ id: 'remote-chat', connection_id: 'remote', profile: 'research' })])
  render(
    <MemoryRouter>
      <PortalConversationHeader paneId="session-tile:remote-chat" />
      <PortalAgentSettingsButton paneId="session-tile:remote-chat" />
      <Location />
    </MemoryRouter>
  )
  // The session title belongs to the tab strip; the conversation header never repeats it.
  expect(screen.queryByRole('heading')).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: 'Agent settings' }))
  expect(screen.getByRole('status').textContent).toBe('?agentProfile=research&connection=remote')
})

it('fails closed for unknown session owners, and resolves cron owners after loading', () => {
  $selectedStoredSessionId.set('scheduled-chat')
  render(
    <MemoryRouter>
      <PortalAgentSettingsButton paneId="workspace" />
      <Location />
    </MemoryRouter>
  )
  expect(screen.getByRole('button', { name: 'Agent settings' }).hasAttribute('disabled')).toBe(true)
  act(() => $cronSessions.set([makeSessionInfo({ id: 'scheduled-chat', connection_id: 'jobs', profile: 'reports' })]))
  fireEvent.click(screen.getByRole('button', { name: 'Agent settings' }))
  expect(screen.getByRole('status').textContent).toBe('?agentProfile=reports&connection=jobs')
})

it('keeps a profile-only primary conversation on its source when another machine is active', () => {
  $apiRequestScope.set({ connectionId: 'foreign', profile: 'research' })
  $sessions.set([makeSessionInfo({ id: 'primary-chat', profile: 'research' })])
  $selectedStoredSessionId.set('primary-chat')
  render(
    <MemoryRouter>
      <PortalAgentSettingsButton paneId="workspace" />
      <Location />
    </MemoryRouter>
  )
  expect(screen.getByRole('button', { name: 'Agent settings' }).hasAttribute('disabled')).toBe(true)
  act(() => $primaryGatewayRoute.set({ connectionId: 'local', mode: 'local' }))
  fireEvent.click(screen.getByRole('button', { name: 'Agent settings' }))
  expect(screen.getByRole('status').textContent).toBe('?agentProfile=research&connection=local')
})

it('drops the conversation header on a page and keeps PortalBandAgentSettings as a no-op', () => {
  $sessions.set([makeSessionInfo({ id: 'main-chat', connection_id: 'local', profile: 'research' })])
  $selectedStoredSessionId.set('main-chat')
  render(
    <MemoryRouter>
      <PortalConversationHeader paneId="workspace" />
      <PortalBandAgentSettings />
      <Location />
    </MemoryRouter>
  )
  expect(screen.getByRole('button', { name: 'Show right sidebar' })).toBeTruthy()
  expect(screen.queryByRole('button', { name: 'Agent settings' })).toBeNull()
  act(() => $workspaceIsPage.set(true))
  expect(screen.queryByRole('button', { name: 'Show right sidebar' })).toBeNull()
})

it('only replaces conversation chrome in Portal, leaving settings and tools alone', () => {
  function Gate({ pane }: { pane: string }) {
    return <output>{String(usePortalConversation(pane))}</output>
  }

  const view = render(<Gate pane="workspace" />)
  expect(screen.getByRole('status').textContent).toBe('true')
  act(() => $workspaceIsPage.set(true))
  expect(screen.getByRole('status').textContent).toBe('false')
  view.rerender(<Gate pane="session-tile:chat" />)
  expect(screen.getByRole('status').textContent).toBe('true')
  view.rerender(<Gate pane="terminal" />)
  expect(screen.getByRole('status').textContent).toBe('false')
  act(() => $shellChoice.set(false))
  view.rerender(<Gate pane="session-tile:chat" />)
  expect(screen.getByRole('status').textContent).toBe('false')
})

it('mounts status polling on demand and retains plugin, menu and action controls', async () => {
  const effect = vi.fn()
  const dispose = vi.fn()
  const run = vi.fn()

  function Status() {
    useEffect(() => {
      effect()

      return dispose
    }, [])

    return (
      <StatusbarControls
        items={[
          { id: 'command-center', title: 'Command Center', onSelect: run },
          { id: 'nav', label: 'Diagnostics', to: '/diagnostics' },
          { id: 'plugin', render: () => <button type="button">Plugin status</button> },
          {
            id: 'gateway',
            label: en.shell.gatewayMenu.gateway,
            variant: 'menu',
            menuItems: [{ id: 'logs', label: 'Logs', onSelect: run }]
          }
        ]}
        sidebar
      />
    )
  }

  $statusbarHiddenIds.set(['command-center'])
  render(
    <MemoryRouter>
      <PortalStatusMenu>{() => <Status />}</PortalStatusMenu>
    </MemoryRouter>
  )
  expect(effect).not.toHaveBeenCalled()
  fireEvent.click(screen.getByRole('button', { name: 'System' }))
  expect(effect).toHaveBeenCalledTimes(1)
  expect(screen.getByRole('button', { name: 'Plugin status' })).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: 'Command Center' }), { shiftKey: true })
  expect(run).toHaveBeenCalledWith({ shiftKey: true })
  fireEvent.keyDown(screen.getByRole('button', { name: en.shell.gatewayMenu.gateway }), { key: 'Enter' })
  fireEvent.click(await screen.findByRole('menuitem', { name: 'Logs' }))
  expect(run).toHaveBeenCalledTimes(2)
  fireEvent.keyDown(screen.getByRole('dialog'), { key: 'Escape' })
  expect(dispose).toHaveBeenCalledTimes(1)
  fireEvent.click(screen.getByRole('button', { name: 'System' }))
  fireEvent.click(screen.getByRole('button', { name: 'Diagnostics' }))
  expect(dispose).toHaveBeenCalledTimes(2)
})

it('keeps an unlisted tile’s explicit owner alias when opening its settings', () => {
  $sessionTiles.set([
    {
      storedSessionId: 'hidden-chat',
      ownerRoute: { connectionId: 'remote', profile: 'research', targetProfile: 'default' }
    }
  ])
  render(
    <MemoryRouter>
      <PortalAgentSettingsButton paneId="session-tile:hidden-chat" />
      <Location />
    </MemoryRouter>
  )
  fireEvent.click(screen.getByRole('button', { name: 'Agent settings' }))
  expect(screen.getByRole('status').textContent).toBe('?agentProfile=research&connection=remote')
})

// A phone has neither the status bar nor the side panel's `+` menu, so the chat bar's View menu is
// its one touch path to the terminal, as the classic bottom bar's button was (HADESK-665). There the
// terminal docks under the chat: left in the tool panel's column it kept the column's width and
// crushed the chat to a sliver.
it('opens and closes the terminal under the chat from the View menu at phone width', () => {
  $widthClass.set('compact')
  $layoutTree.set(
    split('row', [group(['workspace'], { id: 'main' }), group([OVERVIEW_PANE_ID, 'terminal'], { id: 'tools' })])
  )
  $hiddenTreePanes.set(new Set(['terminal']))

  try {
    render(
      <MemoryRouter>
        <PortalConversationHeader paneId="session-tile:chat" />
      </MemoryRouter>
    )

    const terminalItem = () => {
      fireEvent.pointerDown(screen.getByRole('button', { name: en.keybinds.categories.view }), {
        button: 0,
        ctrlKey: false,
        pointerType: 'mouse'
      })

      return screen.getByRole('menuitem', { name: en.sidebar.terminal })
    }

    fireEvent.click(terminalItem())
    expect(isPaneVisible('terminal')).toBe(true)
    // The terminal's zone sits under the chat's, not in the tool panel's column beside it.
    const tree = $layoutTree.get()!
    const chatColumn =
      tree.type === 'split' ? tree.children.find(child => allPaneIds(child).includes('workspace')) : null
    expect(chatColumn?.type === 'split' && chatColumn.orientation).toBe('column')
    expect(chatColumn && allPaneIds(chatColumn)).toEqual(['workspace', 'terminal'])

    fireEvent.click(terminalItem())
    expect(isPaneVisible('terminal')).toBe(false)
  } finally {
    $widthClass.set('wide')
    $hiddenTreePanes.set(new Set())
  }
})

// A preset that gives the terminal its own full-width band (Terminal deck, Quad) already keeps it
// clear of the chat: opening it on a phone must not rewrite the chosen layout into a custom one.
it('leaves a preset terminal band where it is when opened at phone width', () => {
  const deck = split('column', [
    split('row', [group(['workspace'], { id: 'main' }), group([OVERVIEW_PANE_ID], { id: 'tools' })]),
    group(['terminal', 'review'], { id: 'deck' })
  ])

  $widthClass.set('compact')
  $layoutTree.set(deck)
  $hiddenTreePanes.set(new Set(['terminal']))

  try {
    render(
      <MemoryRouter>
        <PortalConversationHeader paneId="session-tile:chat" />
      </MemoryRouter>
    )

    fireEvent.pointerDown(screen.getByRole('button', { name: en.keybinds.categories.view }), {
      button: 0,
      ctrlKey: false,
      pointerType: 'mouse'
    })
    fireEvent.click(screen.getByRole('menuitem', { name: en.sidebar.terminal }))

    expect(isPaneVisible('terminal')).toBe(true)
    expect(allPaneIds($layoutTree.get()!)).toEqual(allPaneIds(deck))
    expect(findGroupOfPane($layoutTree.get()!, 'terminal')?.id).toBe('deck')
  } finally {
    $widthClass.set('wide')
    $hiddenTreePanes.set(new Set())
  }
})

// Wherever a layout puts the terminal, opening it on a phone leaves it above or below the chat,
// never in a row beside it, nested rows included.
it.each([
  ['a side column', split('row', [group(['workspace'], { id: 'main' }), group(['terminal'], { id: 'tools' })])],
  [
    'a row nested in a column',
    split('row', [
      group(['sessions'], { id: 'side' }),
      split('column', [
        split('row', [group(['workspace'], { id: 'main' }), group(['terminal'], { id: 'tools' })]),
        group(['review'], { id: 'band' })
      ])
    ])
  ],
  [
    'a band below the chat row',
    split('column', [
      split('row', [group(['workspace'], { id: 'main' }), group([OVERVIEW_PANE_ID], { id: 'tools' })]),
      group(['terminal'], { id: 'deck' })
    ])
  ]
])('never leaves the terminal beside the chat at phone width (%s)', (_name, layout) => {
  const joining = (node: LayoutNode): LayoutNode | null => {
    if (node.type !== 'split') {
      return null
    }

    const inner = node.children.find(child => ['workspace', 'terminal'].every(id => allPaneIds(child).includes(id)))

    return inner ? (joining(inner) ?? inner) : node
  }

  $widthClass.set('compact')
  $layoutTree.set(layout)
  $hiddenTreePanes.set(new Set(['terminal']))

  try {
    render(
      <MemoryRouter>
        <PortalConversationHeader paneId="session-tile:chat" />
      </MemoryRouter>
    )

    fireEvent.pointerDown(screen.getByRole('button', { name: en.keybinds.categories.view }), {
      button: 0,
      ctrlKey: false,
      pointerType: 'mouse'
    })
    fireEvent.click(screen.getByRole('menuitem', { name: en.sidebar.terminal }))

    const joined = joining($layoutTree.get()!)
    expect(isPaneVisible('terminal')).toBe(true)
    expect(joined?.type === 'split' && joined.orientation).toBe('column')
  } finally {
    $widthClass.set('wide')
    $hiddenTreePanes.set(new Set())
  }
})

