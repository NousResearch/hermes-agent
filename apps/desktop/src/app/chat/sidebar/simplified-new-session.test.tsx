import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, onTestFinished, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import * as openSessionDoor from '@/app/open-session'
import { togglePaneReveal } from '@/components/pane-shell'
import { group, split } from '@/components/pane-shell/tree/model'
import { LayoutTreeRoot } from '@/components/pane-shell/tree/renderer'
import { $layoutTree, $narrowViewport } from '@/components/pane-shell/tree/store'
import { setWorkspaceScope } from '@/components/pane-shell/workspace-scope'
import { registry } from '@/contrib/registry'
import { $pendingBotOpen, getBotOpenGeneration } from '@/plugins/hermes-bots/shared'
import { host } from '@/sdk'
import { agentSidebarKey } from '@/store/agent-sidebar-preferences'
import { $desktopBoot, completeDesktopBoot } from '@/store/boot'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $defaultProfileRoute } from '@/store/default-profile'
import { $fleetRoster } from '@/store/fleet-roster'
import * as gateway from '@/store/gateway'
import * as metrics from '@/store/ia-metrics'
import { previewInterfaceMode } from '@/store/interface-mode'
import { $portalAgentAvatars, setPortalAgentAvatar } from '@/store/portal-agent-avatar'
import { $pendingPortalProjectForNewChat, armPortalProjectNewChat, clearPendingPortalProjectNewChat } from '@/store/portal-projects'
import * as profile from '@/store/profile'
import { $selectedStoredSessionId } from '@/store/session'
import { _resetUserSessionOpenForTests } from '@/store/session-open-intent'
import { $sessionTiles } from '@/store/session-states'
import { $shellChoice } from '@/store/shell-variant'
import { requestSimplifiedNewSession } from '@/store/simplified-new-session'
import { stubResizeObserver } from '@/test/jsdom'
import { makeSessionInfo } from '@/test/session-info'

import { type NewSessionPlacement, startNewSessionDrag } from '../new-session-drag'

import { SimplifiedNewSession } from './simplified-new-session'
import { rankNewSessionAgents } from './simplified-new-session-model'

vi.mock('../new-session-drag', () => ({ startNewSessionDrag: vi.fn() }))

beforeEach(() => {
  completeDesktopBoot()
  $selectedStoredSessionId.set(null)
  $sessionTiles.set([])
  $shellChoice.set(true)
  $apiRequestScope.set({ connectionId: 'alpha', profile: 'research' })
  $connectionsRegistry.set(null)
  $defaultProfileRoute.set(null)
  $fleetRoster.set(null)
  profile.$activeGatewayProfile.set('research')
  profile.$profiles.set([
    { name: 'default', is_default: true },
    { name: 'research', is_default: false }
  ] as typeof profile.$profiles.value)
  vi.spyOn(profile, 'newSessionInAgent').mockImplementation(() => {})
  vi.spyOn(profile, 'newSessionInProfile').mockImplementation(() => {})
})
afterEach(() => {
  cleanup()
  $portalAgentAvatars.set({})
  $selectedStoredSessionId.set(null)
  $sessionTiles.set([])
  vi.restoreAllMocks()
  $shellChoice.set(false)
  $apiRequestScope.set({ connectionId: null, profile: null })
  $defaultProfileRoute.set(null)
  profile.$activeGatewayProfile.set('default')
  profile.$profiles.set([])
  $fleetRoster.set(null)
})

function openPicker() {
  fireEvent.keyDown(screen.getByRole('combobox'), { key: 'Enter' })
}

it.each([
  { name: 'dismisses the drawer', narrow: true, staysOpen: false },
  { name: 'keeps the docked sidebar open', narrow: false, staysOpen: true }
])('$name after starting a new session', ({ narrow, staysOpen }) => {
  stubResizeObserver()
  const dispose = registry.registerMany([
    {
      area: 'panes',
      id: 'sessions',
      data: { collapsible: true, placement: 'left', width: '237px' },
      render: () => <SimplifiedNewSession sessions={[]} />
    },
    { area: 'panes', id: 'workspace', data: { placement: 'main' }, render: () => <div>Chat</div> }
  ])
  const previousNarrow = $narrowViewport.get()
  const previousTree = $layoutTree.get()
  onTestFinished(() => {
    dispose()
    $layoutTree.set(previousTree)
    $narrowViewport.set(previousNarrow)
    _resetUserSessionOpenForTests()
  })
  $layoutTree.set(split('row', [group(['sessions']), group(['workspace'])]))
  $narrowViewport.set(narrow)
  render(<LayoutTreeRoot />, { wrapper: MemoryRouter })
  if (narrow) {
    act(() => togglePaneReveal('sessions', 'open'))
  }

  fireEvent.click(screen.getByRole('button', { name: 'New session' }))

  expect(profile.newSessionInAgent).toHaveBeenCalledWith({ connectionId: 'alpha', profile: 'research' })
  expect(Boolean(screen.queryByRole('button', { name: 'New session' }))).toBe(staysOpen)
})

it('cancels without creating anything, and a pick opens a chat with exactly that gateway’s agent', () => {
  $fleetRoster.set({
    primaryConnectionId: 'alpha',
    sources: [],
    agents: [
      {
        connectionId: 'beta',
        profile: 'research',
        connectionLabel: 'Beta',
        connectionKind: 'remote',
        handle: 'beta::research'
      }
    ]
  } as NonNullable<typeof $fleetRoster.value>)
  render(<SimplifiedNewSession onFallback={vi.fn()} sessions={[]} />)
  openPicker()
  expect(screen.getAllByRole('option')[0].textContent).toContain('research')
  fireEvent.keyDown(screen.getByRole('listbox'), { key: 'Escape' })
  expect(profile.newSessionInAgent).not.toHaveBeenCalled()
  openPicker()
  fireEvent.click(screen.getByRole('option', { name: /research · Beta/ }))
  expect(profile.newSessionInAgent).toHaveBeenCalledExactlyOnceWith({ connectionId: 'beta', profile: 'research' })
})

it('starts blank with this gateway’s default agent and makes no automatic routing promise', () => {
  render(<SimplifiedNewSession onFallback={vi.fn()} sessions={[]} />)
  openPicker()
  fireEvent.click(screen.getByRole('option', { name: /Start blank chat/ }))
  expect(profile.newSessionInAgent).toHaveBeenCalledExactlyOnceWith({ connectionId: 'alpha', profile: 'default' })
})

it('claims the shortcut only while the toggle is on and the picker is mounted', () => {
  expect(requestSimplifiedNewSession()).toBe(false)
  const view = render(<SimplifiedNewSession onFallback={vi.fn()} sessions={[]} />)
  act(() => {
    expect(requestSimplifiedNewSession()).toBe(true)
  })
  expect(screen.queryByRole('listbox')).toBeNull()
  expect(profile.newSessionInAgent).toHaveBeenCalledWith({ connectionId: 'alpha', profile: 'research' })
  act(() => $shellChoice.set(false))
  expect(requestSimplifiedNewSession()).toBe(false)
  view.unmount()
  $shellChoice.set(true)
  expect(requestSimplifiedNewSession()).toBe(false)
})

it('opens a new chat in a split with the button’s agent from the right-click menu', () => {
  const onSplit = vi.fn()
  render(<SimplifiedNewSession onFallback={vi.fn()} onSplit={onSplit} sessions={[]} />)
  fireEvent.contextMenu(screen.getByRole('button', { name: 'New session' }))
  fireEvent.click(screen.getByRole('menuitem', { name: 'Open in split' }))
  expect(onSplit).toHaveBeenCalledExactlyOnceWith('right', {
    profile: 'research',
    route: { connectionId: 'alpha', profile: 'research' }
  })
  expect(profile.newSessionInAgent).not.toHaveBeenCalled()
})

it('drags the row onto a chat zone to create the new chat where it drops', () => {
  const onSplit = vi.fn()
  vi.mocked(startNewSessionDrag).mockClear()
  render(<SimplifiedNewSession onFallback={vi.fn()} onSplit={onSplit} sessions={[]} />)
  fireEvent.pointerDown(screen.getByRole('button', { name: 'New session' }), { button: 0 })
  const [[create]] = vi.mocked(startNewSessionDrag).mock.calls
  create({ anchor: 'workspace', before: null, dir: 'bottom' } satisfies NewSessionPlacement)
  expect(onSplit).toHaveBeenCalledExactlyOnceWith('bottom', {
    anchor: 'workspace',
    before: null,
    profile: 'research',
    route: { connectionId: 'alpha', profile: 'research' }
  })
})

it('falls back to the existing action while the roster is empty', () => {
  profile.$profiles.set([])
  const fallback = vi.fn()
  render(<SimplifiedNewSession onFallback={fallback} sessions={[]} />)
  fireEvent.click(screen.getByRole('button', { name: 'New session' }))
  expect(fallback).toHaveBeenCalledOnce()
})

it('runs the host’s fallback from the shortcut while the roster is empty', () => {
  profile.$profiles.set([])
  const fallback = vi.fn()
  render(<SimplifiedNewSession onFallback={fallback} sessions={[]} />)
  act(() => {
    expect(requestSimplifiedNewSession()).toBe(true)
  })
  expect(fallback).toHaveBeenCalledOnce()
})

it('declines the shortcut when it has neither an agent to start nor a fallback to run', () => {
  profile.$profiles.set([])
  render(<SimplifiedNewSession sessions={[]} />)
  act(() => {
    // A picker-only mount cannot open a chat, so the chord keeps the shell's own fresh draft.
    expect(requestSimplifiedNewSession()).toBe(false)
  })
})

it('ranks the current owner first, then balances frequency and recency without mixing gateways', () => {
  const agents = ['current', 'frequent', 'recent', 'old'].map(name => ({
    id: JSON.stringify(['alpha', name]),
    connectionId: 'alpha',
    profile: name,
    label: name,
    gateway: 'Alpha'
  }))

  const sessions = [
    makeSessionInfo({ id: '1', profile: 'frequent', last_active: 10000000 }),
    makeSessionInfo({ id: '2', profile: 'frequent', last_active: 9999999 }),
    makeSessionInfo({ id: '3', profile: 'recent', last_active: 10000001 }),
    makeSessionInfo({ id: '4', profile: 'old', last_active: 1 }),
    makeSessionInfo({ id: '5', connection_id: 'beta', profile: 'old', last_active: 10000001 })
  ]

  const current = agentSidebarKey({ connectionId: 'alpha', profile: 'current' })

  expect(rankNewSessionAgents(agents, sessions, 'alpha', current, 10000001).map(a => a.profile)).toEqual([
    'current',
    'frequent',
    'recent',
    'old'
  ])
})

it("credits a chat with no machine to the serving owner's agent, not the viewed machine's namesake", () => {
  const agent = (connectionId: string, profile: string) => ({
    id: JSON.stringify([connectionId, profile]),
    connectionId,
    profile,
    label: profile,
    gateway: connectionId
  })

  const agents = [agent('beta', 'writer'), agent('alpha', 'writer'), agent('beta', 'viewed')]
  const sessions = [makeSessionInfo({ id: 'local', profile: 'writer', last_active: 100 })]
  const viewed = agentSidebarKey({ connectionId: 'beta', profile: 'viewed' })

  expect(rankNewSessionAgents(agents, sessions, 'alpha', viewed, 100).map(a => a.id)).toEqual([
    agent('beta', 'viewed').id,
    agent('alpha', 'writer').id,
    agent('beta', 'writer').id
  ])
})

it('supports older gateways without a registry connection identity', () => {
  $apiRequestScope.set({ connectionId: null, profile: 'research' })
  profile.$profiles.set([{ name: 'research', is_default: false }] as typeof profile.$profiles.value)
  render(
    <SimplifiedNewSession
      onFallback={vi.fn()}
      sessions={[makeSessionInfo({ id: 'orphan', profile: 'deleted-agent' })]}
    />
  )
  fireEvent.click(screen.getByRole('button', { name: 'New session' }))
  expect(profile.newSessionInProfile).toHaveBeenCalledWith('research')
  expect(profile.newSessionInAgent).not.toHaveBeenCalled()
  expect(screen.queryByRole('listbox')).toBeNull()
})

it('starts in the current agent with multiple agents without opening the picker', () => {
  render(<SimplifiedNewSession onFallback={vi.fn()} sessions={[]} />)
  fireEvent.click(screen.getByRole('button', { name: 'New session' }))
  expect(screen.queryByRole('listbox')).toBeNull()
  expect(profile.newSessionInAgent).toHaveBeenCalledWith({ connectionId: 'alpha', profile: 'research' })
})

it('opens a chat with the picked agent at once and leaves the button on its own agent', () => {
  render(<SimplifiedNewSession onFallback={vi.fn()} sessions={[]} />)
  openPicker()
  fireEvent.click(screen.getByRole('option', { name: /^Hermes ·/ }))
  expect(profile.newSessionInAgent).toHaveBeenCalledExactlyOnceWith({ connectionId: 'alpha', profile: 'default' })
  expect(screen.queryByRole('listbox')).toBeNull()
  // The pick did not re-target the button or the shortcut: both still use the viewed chat's agent.
  expect(screen.getByRole('combobox').getAttribute('aria-label')).toContain('research')
  act(() => {
    requestSimplifiedNewSession()
  })
  expect(profile.newSessionInAgent).toHaveBeenLastCalledWith({ connectionId: 'alpha', profile: 'research' })
})

it('opens a chat when the picked agent is the one the button already targets', () => {
  render(<SimplifiedNewSession onFallback={vi.fn()} sessions={[]} />)
  openPicker()
  fireEvent.click(screen.getByRole('option', { name: /^research ·/ }))
  expect(profile.newSessionInAgent).toHaveBeenCalledExactlyOnceWith({ connectionId: 'alpha', profile: 'research' })
})

it('starts in the viewed session’s agent without moving the ambient profile', () => {
  $selectedStoredSessionId.set('viewed-default')
  render(
    <SimplifiedNewSession
      onFallback={vi.fn()}
      sessions={[makeSessionInfo({ id: 'viewed-default', connection_id: 'alpha', profile: 'default' })]}
    />
  )
  expect(screen.getByRole('combobox').getAttribute('aria-label')).toContain('Hermes')
  fireEvent.click(screen.getByRole('button', { name: 'New session' }))
  expect(profile.newSessionInAgent).toHaveBeenCalledWith({ connectionId: 'alpha', profile: 'default' })
  expect(profile.$activeGatewayProfile.get()).toBe('research')
})

it('uses a hidden chat’s exact tile owner and preserves its remote profile mapping', () => {
  $selectedStoredSessionId.set('hidden-chat')
  $sessionTiles.set([
    {
      storedSessionId: 'hidden-chat',
      ownerRoute: { connectionId: 'beta', profile: 'research', targetProfile: 'default' }
    }
  ])
  $fleetRoster.set({
    primaryConnectionId: 'alpha',
    sources: [],
    agents: [
      {
        connectionId: 'beta',
        profile: 'research',
        targetProfile: 'default',
        connectionLabel: 'Beta',
        connectionKind: 'remote',
        handle: 'beta::research'
      }
    ]
  } as NonNullable<typeof $fleetRoster.value>)
  render(<SimplifiedNewSession onFallback={vi.fn()} sessions={[]} />)
  expect(screen.getByRole('combobox').getAttribute('aria-label')).toContain('research · Beta')
  fireEvent.click(screen.getByRole('button', { name: 'New session' }))
  expect(profile.newSessionInAgent).toHaveBeenCalledWith({
    connectionId: 'beta',
    profile: 'research',
    targetProfile: 'default'
  })
  openPicker()
  fireEvent.click(screen.getByRole('option', { name: /^Hermes ·/ }))
  expect(profile.newSessionInAgent).toHaveBeenLastCalledWith({ connectionId: 'alpha', profile: 'default' })
})

it('does not count a shortcut-created session as a dismissed picker', () => {
  const record = vi.spyOn(metrics, 'recordIaAction')
  render(<SimplifiedNewSession onFallback={vi.fn()} sessions={[]} />)
  openPicker()
  act(() => {
    requestSimplifiedNewSession()
  })
  expect(record).toHaveBeenCalledWith('ia.new_session.specific')
  expect(record).not.toHaveBeenCalledWith('ia.new_session.dismissed')
})

it('targets the agent pinned for the draft on screen, not the ambient profile', () => {
  profile.$newChatRoute.set({ connectionId: 'alpha', profile: 'default' })
  render(<SimplifiedNewSession onFallback={vi.fn()} sessions={[]} />)

  expect(screen.getByRole('combobox').getAttribute('aria-label')).toContain('Hermes')
  fireEvent.click(screen.getByRole('button', { name: 'New session' }))
  expect(profile.newSessionInAgent).toHaveBeenCalledWith({ connectionId: 'alpha', profile: 'default' })
  profile.$newChatRoute.set(null)
})

it('starts with the agent whose card was just clicked while its chat is still on the way (#179294)', () => {
  onTestFinished(() => $pendingBotOpen.set(null))
  const view = render(<SimplifiedNewSession onFallback={vi.fn()} sessions={[]} />)
  const generation = getBotOpenGeneration()

  act(() => $pendingBotOpen.set({ generation, key: 'alpha::default' }))
  act(() => void fireEvent.click(view.container.querySelector('.portal-new-session-main')!))

  expect(profile.newSessionInAgent).toHaveBeenCalledExactlyOnceWith({ connectionId: 'alpha', profile: 'default' })
  // The clicked chat must not land on top of the new one.
  expect(getBotOpenGeneration()).toBeGreaterThan(generation)
})

it('goes to the chat fronted since the click, not to the agent still loading (#179294)', () => {
  onTestFinished(() => $pendingBotOpen.set(null))
  const view = render(
    <SimplifiedNewSession
      onFallback={vi.fn()}
      sessions={[makeSessionInfo({ id: 'other-tab', connection_id: 'alpha', profile: 'research' })]}
    />
  )

  const generation = getBotOpenGeneration()
  act(() => $pendingBotOpen.set({ generation, key: 'alpha::default' }))
  act(() => $selectedStoredSessionId.set('other-tab'))
  act(() => void fireEvent.click(view.container.querySelector('.portal-new-session-main')!))

  expect(profile.newSessionInAgent).toHaveBeenCalledExactlyOnceWith({ connectionId: 'alpha', profile: 'research' })
  expect(getBotOpenGeneration()).toBeGreaterThan(generation)
})

it('a new tab is not covered by the clicked agent\'s chat still connecting behind it (#179294)', async () => {
  previewInterfaceMode('advanced')
  onTestFinished(() => {
    $pendingBotOpen.set(null)
    previewInterfaceMode(null)
    setWorkspaceScope('sessions')
  })
  $selectedStoredSessionId.set('open-chat')
  const connected = Promise.withResolvers<void>()
  vi.spyOn(gateway, 'openGatewayForAgent').mockReturnValue(connected.promise)
  const front = vi.spyOn(openSessionDoor, 'openSession').mockImplementation(() => {})
  const onSplit = vi.fn()
  const view = render(<SimplifiedNewSession onFallback={vi.fn()} onSplit={onSplit} sessions={[]} />)
  act(() => $pendingBotOpen.set({ generation: getBotOpenGeneration(), key: 'alpha::default' }))

  const opening = host.openSession('ongoing-chat', {
    route: { connectionId: 'alpha', mode: 'remote', profile: 'default', targetProfile: 'default' },
    workspaceMode: 'bots',
    workspaceOwnerKey: 'alpha::default'
  })

  const settled = opening.catch(() => undefined)
  act(() => void fireEvent.click(view.container.querySelector('.portal-new-session-main')!))
  connected.resolve()
  await settled

  expect(onSplit).toHaveBeenCalledOnce()
  expect(front).not.toHaveBeenCalled()
})

it('starts blank with the saved default agent on this machine and keeps remote defaults separate', () => {
  $defaultProfileRoute.set({ connectionId: 'alpha', profile: 'research' })
  const view = render(<SimplifiedNewSession onFallback={vi.fn()} sessions={[]} />)
  openPicker()
  fireEvent.click(screen.getByRole('option', { name: /Start blank chat/ }))
  expect(profile.newSessionInAgent).toHaveBeenLastCalledWith({ connectionId: 'alpha', profile: 'research' })

  $defaultProfileRoute.set({ connectionId: 'beta', profile: 'research' })
  view.rerender(<SimplifiedNewSession onFallback={vi.fn()} sessions={[]} />)
  openPicker()
  fireEvent.click(screen.getByRole('option', { name: /Start blank chat/ }))
  expect(profile.newSessionInAgent).toHaveBeenLastCalledWith({ connectionId: 'alpha', profile: 'default' })

  $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
  $defaultProfileRoute.set({ connectionId: null, profile: 'research' })
  view.rerender(<SimplifiedNewSession onFallback={vi.fn()} sessions={[]} />)
  openPicker()
  fireEvent.click(screen.getByRole('option', { name: /Start blank chat/ }))
  expect(profile.newSessionInAgent).toHaveBeenLastCalledWith({ connectionId: 'local', profile: 'research' })
})

it('leads the trigger and every agent row with that agent’s own orb', () => {
  $fleetRoster.set({
    primaryConnectionId: 'alpha',
    sources: [],
    agents: [
      {
        connectionId: 'beta',
        profile: 'research',
        connectionLabel: 'Beta',
        connectionKind: 'remote',
        handle: 'beta::research'
      }
    ]
  } as NonNullable<typeof $fleetRoster.value>)
  // Appearance is stored per connection (HADESK-291): each row must resolve its OWN slot, so the
  // three same-named agents on two machines can be told apart by artwork.
  setPortalAgentAvatar('research', { index: 71 }, 'alpha')
  setPortalAgentAvatar('research', { index: 200, inverted: true }, 'beta')
  setPortalAgentAvatar('default', { index: 42 }, 'alpha')

  render(<SimplifiedNewSession onFallback={vi.fn()} sessions={[]} />)

  const orbIn = (node: Element | null) => node?.querySelector<HTMLElement>('[data-slot="agent-orb"]')
  const indexOf = (row: Element) => orbIn(row)?.getAttribute('data-avatar-index')

  const trigger = screen.getByRole('combobox')
  expect(indexOf(trigger)).toBe('71')

  openPicker()
  const rows = screen.getAllByRole('option')
  // connectionId + profile reach the resolver: three rows, same profile twice across two machines,
  // each carrying its own stored orb.
  expect(rows.map(indexOf)).toEqual(expect.arrayContaining(['71', '200', '42']))
  const remote = rows.find(row => row.textContent?.includes('Beta'))
  expect(remote && indexOf(remote)).toBe('200')
  expect(remote && orbIn(remote)?.getAttribute('data-inverted')).toBe('true')
})

describe('New chat while main holds a chat (#166424)', () => {
  const research = { profile: 'research', route: { connectionId: 'alpha', profile: 'research' } }

  beforeEach(() => {
    clearPendingPortalProjectNewChat()
    previewInterfaceMode('advanced')
  })
  afterEach(() => {
    clearPendingPortalProjectNewChat()
    previewInterfaceMode(null)
  })

  it('stacks a new tab instead of replacing the main chat', () => {
    $selectedStoredSessionId.set('open-chat')
    const onSplit = vi.fn()
    render(<SimplifiedNewSession onFallback={vi.fn()} onSplit={onSplit} sessions={[]} />)
    fireEvent.click(screen.getByRole('button', { name: 'New session' }))
    expect(onSplit).toHaveBeenCalledExactlyOnceWith('center', research)
    expect(profile.newSessionInAgent).not.toHaveBeenCalled()
  })

  it('stacks a picked agent as a new tab too', () => {
    $selectedStoredSessionId.set('open-chat')
    const onSplit = vi.fn()
    render(<SimplifiedNewSession onFallback={vi.fn()} onSplit={onSplit} sessions={[]} />)
    openPicker()
    fireEvent.click(screen.getByRole('option', { name: /^Hermes ·/ }))
    expect(onSplit).toHaveBeenCalledExactlyOnceWith('center', {
      profile: 'default',
      route: { connectionId: 'alpha', profile: 'default' }
    })
    expect(profile.newSessionInAgent).not.toHaveBeenCalled()
  })

  it('takes the main chat when main is empty', () => {
    const onSplit = vi.fn()
    render(<SimplifiedNewSession onFallback={vi.fn()} onSplit={onSplit} sessions={[]} />)
    fireEvent.click(screen.getByRole('button', { name: 'New session' }))
    expect(onSplit).not.toHaveBeenCalled()
    expect(profile.newSessionInAgent).toHaveBeenCalledWith({ connectionId: 'alpha', profile: 'research' })
  })

  it('takes main while Hermes is still starting: nothing can create a tab yet', () => {
    $desktopBoot.set({ ...$desktopBoot.get(), running: true })
    $selectedStoredSessionId.set('open-chat')
    const onSplit = vi.fn()
    render(<SimplifiedNewSession onFallback={vi.fn()} onSplit={onSplit} sessions={[]} />)
    fireEvent.click(screen.getByRole('button', { name: 'New session' }))
    expect(onSplit).not.toHaveBeenCalled()
    expect(profile.newSessionInAgent).toHaveBeenCalledWith({ connectionId: 'alpha', profile: 'research' })
  })

  it('keeps replacing the main chat in Simple mode, where only a ⌘/⌃-click stacks', () => {
    previewInterfaceMode('simple')
    $selectedStoredSessionId.set('open-chat')
    const onSplit = vi.fn()
    render(<SimplifiedNewSession onFallback={vi.fn()} onSplit={onSplit} sessions={[]} />)
    fireEvent.click(screen.getByRole('button', { name: 'New session' }))
    expect(onSplit).not.toHaveBeenCalled()
    expect(profile.newSessionInAgent).toHaveBeenCalledOnce()

    fireEvent.click(screen.getByRole('button', { name: 'New session' }), { metaKey: true })
    expect(onSplit).toHaveBeenCalledExactlyOnceWith('center', research)
    expect(profile.newSessionInAgent).toHaveBeenCalledOnce()
  })

  it('takes the main chat on a plain click or pick in a Webapp tab, whose URL names main; ⌘-click still stacks', () => {
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    onTestFinished(() => {
      delete window.document.documentElement.dataset.hermesDesktopHost
    })
    $selectedStoredSessionId.set('open-chat')
    const onSplit = vi.fn()
    render(<SimplifiedNewSession onFallback={vi.fn()} onSplit={onSplit} sessions={[]} />)
    fireEvent.click(screen.getByRole('button', { name: 'New session' }))
    openPicker()
    fireEvent.click(screen.getByRole('option', { name: /^Hermes ·/ }))
    expect(onSplit).not.toHaveBeenCalled()
    expect(profile.newSessionInAgent).toHaveBeenNthCalledWith(1, { connectionId: 'alpha', profile: 'research' })
    expect(profile.newSessionInAgent).toHaveBeenNthCalledWith(2, { connectionId: 'alpha', profile: 'default' })

    fireEvent.click(screen.getByRole('button', { name: 'New session' }), { ctrlKey: true })
    expect(onSplit).toHaveBeenCalledExactlyOnceWith('center', research)
  })

  it('only advertises session.new when the plain click also takes main', () => {
    const { container } = render(<SimplifiedNewSession onFallback={vi.fn()} onSplit={vi.fn()} sessions={[]} />)
    const shortcut = () => container.querySelector('[data-slot="new-session-shortcut"]')

    expect(shortcut()).not.toBeNull()
    act(() => $selectedStoredSessionId.set('open-chat'))
    expect(shortcut()).toBeNull()
    act(() => previewInterfaceMode('simple'))
    expect(shortcut()).not.toBeNull()
  })

  it('leaves the session.new shortcut on the main chat', () => {
    $selectedStoredSessionId.set('open-chat')
    const onSplit = vi.fn()
    render(<SimplifiedNewSession onFallback={vi.fn()} onSplit={onSplit} sessions={[]} />)
    act(() => {
      requestSimplifiedNewSession()
    })
    expect(onSplit).not.toHaveBeenCalled()
    expect(profile.newSessionInAgent).toHaveBeenCalledWith({ connectionId: 'alpha', profile: 'research' })
  })

  it('clears an armed project draft before opening a generic chat tab via ⌘-click', () => {
    armPortalProjectNewChat({ connectionId: 'alpha', profile: 'research' }, 'proj-1', [])
    expect($pendingPortalProjectForNewChat.get()?.projectId).toBe('proj-1')

    const onSplit = vi.fn()
    render(<SimplifiedNewSession onFallback={vi.fn()} onSplit={onSplit} sessions={[]} />)
    fireEvent.click(screen.getByRole('button', { name: 'New session' }), { metaKey: true })

    expect($pendingPortalProjectForNewChat.get()).toBeNull()
    expect(onSplit).toHaveBeenCalledExactlyOnceWith('center', research)
    expect(profile.newSessionInAgent).not.toHaveBeenCalled()
  })
})
