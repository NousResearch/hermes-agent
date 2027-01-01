import type * as PluginSdk from '@hermes/plugin-sdk'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { useState } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { newAgentTarget } from '@/app/agent-settings/new-agent-button'
import { $workspaceIsPage, type AgentDecorationContribution, SIDEBAR_AGENT_DECORATION_AREA } from '@/app/routes'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { group, split } from '@/components/pane-shell/tree/model'
import { $activeTreeGroup, $layoutTree } from '@/components/pane-shell/tree/store'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { $pluginRecords } from '@/contrib/plugins-store'
import { registry } from '@/contrib/registry'
import type { DesktopAgentRoster, DesktopConnectionsRegistry } from '@/global'
import type { SessionInfo } from '@/hermes'
import { en } from '@/i18n/en'
import { TOUCH_POINTER_QUERY } from '@/lib/touch-interaction'
import { $botMeta, $lastRoster } from '@/plugins/hermes-bots/data'
import { botsText } from '@/plugins/hermes-bots/i18n'
import { rosterSectionRenderers } from '@/plugins/hermes-bots/roster-pane-sections'
import { botWorkspaceOwnerKey } from '@/plugins/hermes-bots/routing'
import { $botSections } from '@/plugins/hermes-bots/user-sections'
import { $hiddenSidebarAgents, $hiddenSidebarAgentsExpanded } from '@/store/agent-sidebar-preferences'
import { completeDesktopBoot } from '@/store/boot'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $openConnectionSockets } from '@/store/connection-sockets'
import { $fleetRoster } from '@/store/fleet-roster'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { previewInterfaceMode } from '@/store/interface-mode'
import { $sidebarShowArchived, $sidebarStatusFilter } from '@/store/layout'
import { $portalAgentOrderByMachine, $portalMachineOrder } from '@/store/portal-agent-order'
import * as profile from '@/store/profile'
import {
  $activeSessionId,
  $connection,
  $freshDraftKey,
  $freshDraftReady,
  $gatewayState,
  $selectedStoredSessionId,
  $sessionProfilesTruncated,
  $sessionProfilesUsage
} from '@/store/session'
import { recordRuntimeSessionEventScope } from '@/store/session-runtime-owners'
import { $sessionTiles } from '@/store/session-states'
import {
  $unreadFinishedMarkers,
  $unseenBotReplies,
  ackStoredSessionId,
  markSessionUnreadFinished,
  ownerUnreadId,
  setBotChatUnreadOwners
} from '@/store/session-unread'
import { stubMenuDomApis } from '@/test/jsdom'
import { makeSessionInfo } from '@/test/session-info'

import { $dismissedMainDraftKey } from '../provisional-chats'
import type * as BotChatRow from '../simplified-bot-chat-row'
import { agentKey, type SimplifiedAgent, useSimplifiedAgents } from '../use-simplified-agents'

import { useNewAgentOffers } from './new-agent-offers'
import { PortalAgentGroups } from './portal-agent-groups'
import type * as AgentScreen from './portal-agent-screen'
import { PortalBotAgentDialogs } from './portal-bot-agent-items'

// Bot Mode loaded; its Screen row stands in as a marker, so mounting it (which reads a status) shows.
const botMode = vi.hoisted(() => ({ loaded: true }))
vi.mock('@/plugins/hermes-bots/i18n', async original =>
  (await import('@/test/bots-screen-mocks')).botsI18nMock(original)
)
vi.mock('@hermes/plugin-sdk', async importOriginal => {
  const sdk = await importOriginal<typeof PluginSdk>()

  return { ...sdk, host: { ...sdk.host, requestProfile: async () => ({ profiles: [] }) } }
})
const drawnHeadings = vi.hoisted(() => [] as string[])
vi.mock('../simplified-bot-chat-row', async original => {
  const real = await original<typeof BotChatRow>()

  return {
    ...real,
    // A plain wrapper, so it draws exactly when the heading around it does.
    SimplifiedBotChatRow: (props: Parameters<typeof real.SimplifiedBotChatRow>[0]) => {
      drawnHeadings.push(props.agent.profile)

      return <real.SimplifiedBotChatRow {...props} />
    },
    useBotModeLoaded: () => botMode.loaded
  }
})
// Opening a device dropdown reads the statusbar's live status; here the machine is simply up.
vi.mock('@/app/shell/hooks/use-status-snapshot', () => ({
  useStatusSnapshot: () => ({
    inferenceStatus: { ready: true, source: 'probe' },
    statusSnapshot: null
  })
}))
vi.mock('./portal-agent-screen', async original => ({
  ...(await original<typeof AgentScreen>()),
  AgentScreenRow: ({ agent }: { agent: SimplifiedAgent }) => <i data-agent={agent.profile} data-testid="screen-row" />
}))
// Pointer-drag targeting snapshots the live pane zones; here one chat zone stands in.
vi.mock('../../tile-zone-host', () => ({ tileZoneHost: () => ({ chat: true, pane: 'workspace' }) }))

const agent = (connectionId: string, profile: string, gateway: string): SimplifiedAgent => ({
  connectionId,
  gateway,
  id: JSON.stringify([connectionId, profile]),
  label: profile,
  profile
})

const source = (connectionId: string) => ({ connectionId, label: connectionId, reachable: true })
const installed = (connectionId: string, profile: string) => ({ connectionId, profile })
const onNewAgent = vi.fn()
const onNewSessionSplit = vi.fn()

/** Studio is this window's machine; Lab box is another. */
function Groups(props: Omit<Parameters<typeof PortalAgentGroups>[0], 'newAgent'>) {
  return <PortalAgentGroups {...props} newAgent={useNewAgentOffers(props.agents)} />
}

function groupsTree(
  agents: SimplifiedAgent[],
  expanded: Record<string, boolean> = {},
  onToggle = () => {},
  query = '',
  sessionsByAgent: ReadonlyMap<string, SessionInfo[]> = new Map(),
  owner: null | string = 'studio',
  filtering = false
) {
  return (
    <MemoryRouter>
      <StableNavigateProvider>
        <RootTooltipProvider>
          <Groups
            agents={{ agents, owner, sessionsByAgent }}
            allSessions={[]}
            expanded={expanded}
            filtering={filtering}
            onNewAgent={onNewAgent}
            onNewSessionSplit={onNewSessionSplit}
            onOpenAgent={() => {}}
            onResumeSession={() => {}}
            onToggle={onToggle}
            pending={null}
            query={query}
            renderSessions={() => null}
            scrollRef={{ current: null }}
          />
        </RootTooltipProvider>
      </StableNavigateProvider>
    </MemoryRouter>
  )
}

function mount(
  agents: SimplifiedAgent[],
  expanded: Record<string, boolean> = {},
  onToggle = () => {},
  query = '',
  sessionsByAgent: Map<string, SessionInfo[]> = new Map(),
  owner: null | string = 'studio',
  filtering = false
) {
  return render(groupsTree(agents, expanded, onToggle, query, sessionsByAgent, owner, filtering))
}

function LiveGroups({ sessions }: { sessions: SessionInfo[] }) {
  const { agents, owner, sessionsByAgent } = useSimplifiedAgents(sessions)

  return groupsTree(agents, {}, undefined, '', sessionsByAgent, owner)
}

const newAgentOn = (machine: string) =>
  screen.getByRole('button', { name: new RegExp(`^${en.profiles.newProfile}.*: ${machine}$`) })

/** One machine whose agent disclosures and selected chats the test can actually toggle. */
function StatefulGroups({ filtering = false, many }: { filtering?: boolean; many: SimplifiedAgent[] }) {
  const [expanded, setExpanded] = useState<Record<string, boolean>>({})
  const sessions = new Map(many.map(one => [agentKey(one), [{} as SessionInfo]]))

  return (
    <MemoryRouter>
      <StableNavigateProvider>
        <RootTooltipProvider>
          <Groups
            agents={{ agents: many, owner: 'studio', sessionsByAgent: sessions }}
            allSessions={[]}
            expanded={expanded}
            filtering={filtering}
            onNewAgent={onNewAgent}
            onNewSessionSplit={onNewSessionSplit}
            onOpenAgent={() => {}}
            onResumeSession={() => {}}
            onToggle={(id, open) => setExpanded(current => ({ ...current, [id]: !open }))}
            pending={null}
            query=""
            renderSessions={(_sessions, one) => (
              <button
                aria-current={one.profile === 'default' ? 'page' : undefined}
                className="portal-session-row"
                type="button"
              >
                {one.profile} chat
              </button>
            )}
            scrollRef={{ current: null }}
          />
        </RootTooltipProvider>
      </StableNavigateProvider>
    </MemoryRouter>
  )
}

beforeEach(() => {
  completeDesktopBoot()
  stubMenuDomApis()
  previewInterfaceMode('advanced')
  onNewAgent.mockReset()
  onNewSessionSplit.mockReset()
  $activeSessionId.set(null)
  $selectedStoredSessionId.set(null)
  vi.spyOn(profile, 'newSessionInAgent').mockImplementation(() => {})
  vi.spyOn(profile, 'newSessionInProfile').mockImplementation(() => {})
  $gatewayState.set('open')
  $connection.set({ connectionId: 'studio' } as never)
  $fleetRoster.set({
    agents: [installed('studio', 'default'), installed('lab', 'ops')],
    sources: [source('studio'), source('lab')]
  } as never)
  $portalMachineOrder.set(['studio', 'lab'])
})

afterEach(() => {
  cleanup()
  previewInterfaceMode(null)
  vi.restoreAllMocks()
  $activeSessionId.set(null)
  $selectedStoredSessionId.set(null)
  $botMeta.set({})
  $lastRoster.set([])
  $fleetRoster.set(null)
  $connectionsRegistry.set(null)
  $sidebarStatusFilter.set([])
  $sidebarShowArchived.set(false)
  $portalAgentOrderByMachine.set({})
  $portalMachineOrder.set([])
  $hiddenSidebarAgents.set([])
  profile.$profiles.set([])
  $connection.set(null)
  $gatewayState.set('idle')
  $apiRequestScope.set({ connectionId: null, profile: null })
  $hiddenSidebarAgents.set([])
  $hiddenSidebarAgentsExpanded.set(false)
  $sessionProfilesUsage.set({})
  $sessionProfilesTruncated.set({})
  $sessionTiles.set([])
})

describe('expanded agent decorations', () => {
  const studio = { ...agent('studio', 'alias', 'Studio'), targetProfile: 'ops' }
  const lab = agent('lab', 'ops', 'Lab box')
  const owner = (connectionId: string, id = 'root', tip = 'tip') => ({
    connectionId,
    profile: 'ops',
    id,
    tip,
    alias: 'alias',
    focused: false,
    onStart: vi.fn(),
    onRead: vi.fn(),
    onRotate: vi.fn(),
    consumePolledFinish: () => false
  })
  const register = (attach: AgentDecorationContribution['attach']) =>
    registry.register({ area: SIDEBAR_AGENT_DECORATION_AREA, id: 'test-decoration', data: { attach } })
  const paint = { target: 'border', tint: '#11bb66' } as const
  const roster = (id = 'root', tip = 'tip') =>
    $lastRoster.set(
      [studio, lab].map(row => ({
        canonical_session: { id, resolved_id: tip },
        connectionId: row.connectionId!,
        name: row.profile,
        remoteSource: true,
        sourceReachable: true,
        sourceScoped: true,
        targetProfile: 'ops'
      }))
    )
  const reply = (connectionId: string) => {
    markSessionUnreadFinished('root', 'ops', connectionId)
    $unseenBotReplies.set({ ...$unseenBotReplies.get(), [ownerUnreadId('root', 'ops', connectionId)]: true })
  }
  const original = $openConnectionSockets.get()
  beforeEach(() => {
    $pluginRecords.set({ 'hermes-bots': { id: 'hermes-bots', kind: 'bundled', name: 'Bot Mode', status: 'loaded' } })
    roster()
    $openConnectionSockets.set(new Set(['studio', 'lab']))
    setBotChatUnreadOwners([owner('studio'), owner('lab')])
  })
  afterEach(() => {
    $pluginRecords.set({})
    $unseenBotReplies.set({})
    setBotChatUnreadOwners([])
    $unreadFinishedMarkers.set({})
    $openConnectionSockets.set(original)
  })

  it('distinguishes a restored mark from edges, even for identical root ids and aliased profiles', () => {
    const change = vi.fn()
    const attach = vi.fn<AgentDecorationContribution['attach']>((snapshot, update) => {
      expect(Object.isFrozen(snapshot)).toBe(true)
      const draw = (unread: boolean) => update(unread ? paint : null)
      draw(snapshot.unread)
      return {
        onChange: unread => {
          change(snapshot.connectionId, unread)
          draw(unread)
        },
        dispose: vi.fn()
      }
    })
    reply('studio')
    const off = register(attach)
    try {
      const { container } = mount([studio, lab])
      expect(attach.mock.calls.map(([snapshot]) => snapshot)).toEqual([
        { connectionId: 'studio', profile: 'ops', unread: true },
        { connectionId: 'lab', profile: 'ops', unread: false }
      ])
      const painted = () => container.querySelectorAll('.portal-agent-decoration')
      expect(painted()).toHaveLength(1)
      expect(painted()[0]?.getAttribute('aria-hidden')).toBe('true')
      act(() => {
        reply('studio')
        markSessionUnreadFinished('side-chat', 'ops', 'studio')
        markSessionUnreadFinished('root', 'alias', 'lab')
        roster('root', 'rotated')
        setBotChatUnreadOwners([owner('studio', 'root', 'rotated'), owner('lab')])
      })
      expect(attach).toHaveBeenCalledTimes(2)
      expect(change).not.toHaveBeenCalled()
      act(() => {
        markSessionUnreadFinished('root', 'ops', 'lab')
      })
      expect(change).not.toHaveBeenCalled()
      act(() => reply('lab'))
      expect(screen.getByRole('button', { name: 'ops, Unread' })).toBeTruthy()
      expect(painted()).toHaveLength(2)
      act(() => {
        ackStoredSessionId('root', 'ops', 'studio')
      })
      expect(change.mock.calls).toEqual([
        ['lab', true],
        ['studio', false]
      ])
      expect(painted()).toHaveLength(1)
    } finally {
      act(off)
    }
  })

  it('retires the decoration when the card loses Bot Mode or its canonical roster row', () => {
    const dispose = vi.fn()
    const change = vi.fn()
    const attach = vi.fn<AgentDecorationContribution['attach']>((_, update) => {
      update(paint)
      return { onChange: change, dispose }
    })
    const off = register(attach)
    const loaded = $pluginRecords.get()
    try {
      const { container } = mount([lab])
      const layer = () => container.querySelector('.portal-agent-decoration')
      expect(layer()).not.toBeNull()
      act(() => {
        $pluginRecords.set({})
        reply('lab')
      })
      expect(layer()).toBeNull()
      expect(dispose).toHaveBeenCalledTimes(1)
      act(() => $pluginRecords.set(loaded))
      expect(attach.mock.calls[1]?.[0].unread).toBe(true)
      act(() => $lastRoster.set([]))
      expect(layer()).toBeNull()
      expect(dispose).toHaveBeenCalledTimes(2)
      expect(change).not.toHaveBeenCalled()
    } finally {
      act(off)
    }
  })

  it('uses the window gateway for its own agent and retires the attachment before another edge', () => {
    const previous = $primaryGatewayRoute.get()
    const dispose = vi.fn()
    const change = vi.fn()
    const attach = vi.fn<AgentDecorationContribution['attach']>((snapshot, update) => {
      update(snapshot.unread ? paint : null)
      return { onChange: change, dispose }
    })
    const off = register(attach)
    try {
      $primaryGatewayRoute.set({ connectionId: 'studio', mode: 'remote' })
      $gatewayState.set('closed')
      // A secondary socket must not stand in for the closed window gateway.
      const { container, unmount } = mount([studio])
      const layer = () => container.querySelector('.portal-agent-decoration')
      expect(attach).not.toHaveBeenCalled()
      act(() => {
        $openConnectionSockets.set(new Set())
        $gatewayState.set('open')
      })
      expect(attach.mock.calls[0]?.[0].unread).toBe(false)
      act(() => {
        $gatewayState.set('closed')
        reply('studio')
      })
      expect(change).not.toHaveBeenCalled()
      expect(dispose).toHaveBeenCalledTimes(1)
      act(() => $gatewayState.set('open'))
      expect(attach.mock.calls[1]?.[0].unread).toBe(true)
      expect(layer()).not.toBeNull()
      act(() => attach.mock.calls[0]?.[1](null))
      expect(layer()).not.toBeNull()
      unmount()
      expect(dispose).toHaveBeenCalledTimes(2)
      act(() => {
        ackStoredSessionId('root', 'ops', 'studio')
      })
      expect(change).not.toHaveBeenCalled()
    } finally {
      act(() => {
        off()
        $primaryGatewayRoute.set(previous)
      })
    }
  })

  it('revokes a replaced registration and confines invalid paint and callback failures to their layer', () => {
    const error = vi.spyOn(console, 'error').mockImplementation(() => {})
    const dispose = vi.fn()
    const stale = vi.fn()
    let off = register((_, update) => {
      update(paint)
      return { onChange: stale, dispose }
    })
    try {
      const { container } = mount([lab])
      const layer = () => container.querySelector('.portal-agent-decoration')
      expect(layer()).not.toBeNull()
      const failed = vi.fn()
      act(() => {
        off()
        reply('lab')
        off = register((_, update) => {
          update({ ...paint, tint: 'url(invalid)' })
          return {
            onChange: () => {
              update({ ...paint, target: 'fill' })
              throw new Error('bad plugin')
            },
            dispose: failed
          }
        })
      })
      expect(stale).not.toHaveBeenCalled()
      expect(dispose).toHaveBeenCalledTimes(1)
      expect(layer()).toBeNull()
      act(() => {
        ackStoredSessionId('root', 'ops', 'lab')
      })
      expect(error).toHaveBeenCalledOnce()
      expect(failed).toHaveBeenCalledOnce()
      expect(layer()).toBeNull()
      expect(container.querySelector('.portal-agent-chat')).not.toBeNull()
    } finally {
      act(off)
    }
  })

  it('retires old paints and starts with a snapshot on collapse, root change, owner loss, disconnect and unload', () => {
    const dispose = vi.fn()
    const change = vi.fn()
    const attach = vi.fn<AgentDecorationContribution['attach']>((_, update) => {
      update({ ...paint, target: 'avatar', pulseMs: 2, intensity: 3 })
      return { onChange: change, dispose }
    })
    const off = register(attach)
    const { container, rerender } = mount([lab])
    const layer = () => container.querySelector<HTMLElement>('.portal-agent-decoration')
    expect(layer()?.style.animationDuration).toBe('750ms')
    expect(layer()?.style.opacity).toBe('1')
    rerender(groupsTree([lab], { [agentKey(lab)]: false }))
    expect(layer()).toBeNull()
    act(() => {
      reply('lab')
    })
    rerender(groupsTree([lab]))
    expect(attach.mock.calls[1]?.[0].unread).toBe(true)
    act(() => {
      setBotChatUnreadOwners([owner('lab', 'new')])
    })
    expect(layer()).toBeNull()
    act(() => roster('new'))
    expect(attach.mock.calls[2]?.[0].unread).toBe(false)
    act(() => {
      attach.mock.calls[1]?.[1](null)
    })
    expect(layer()).not.toBeNull()
    act(() => {
      setBotChatUnreadOwners([owner('lab'), owner('lab', 'new')])
    })
    expect(layer()).toBeNull()
    act(() => {
      roster()
      setBotChatUnreadOwners([owner('lab')])
    })
    act(() => {
      $openConnectionSockets.set(new Set())
      ackStoredSessionId('root', 'ops', 'lab')
    })
    expect(layer()).toBeNull()
    act(() => {
      $openConnectionSockets.set(new Set(['lab']))
    })
    expect(layer()).not.toBeNull()
    act(off)
    expect(layer()).toBeNull()
    expect(dispose).toHaveBeenCalledTimes(5)
    expect(change).not.toHaveBeenCalled()
  })
})

it('gives every machine its own New agent, each for its own machine', () => {
  mount([agent('studio', 'default', 'Studio'), agent('lab', 'ops', 'Lab box')])

  fireEvent.click(newAgentOn('Lab box'))
  expect(onNewAgent).toHaveBeenLastCalledWith({ connectionId: 'lab', profile: 'ops' })

  fireEvent.click(newAgentOn('Studio'))
  expect(onNewAgent).toHaveBeenLastCalledWith({ connectionId: 'studio', profile: 'default' })
})

it('HADESK-625: folds a machine while a status filter is active', () => {
  render(<StatefulGroups filtering many={[agent('studio', 'default', 'Studio'), agent('lab', 'ops', 'Lab box')]} />)

  expect(screen.getByText('ops chat')).toBeTruthy()

  fireEvent.click(screen.getAllByRole('button', { name: en.shell.gatewayMenu.collapseAgentsFor('Lab box') })[0]!)

  expect(screen.queryByText('ops chat')).toBeNull()
})

it('HADESK-625: folds an agent card while a status filter is active', () => {
  render(<StatefulGroups filtering many={[agent('studio', 'default', 'Studio')]} />)

  expect(screen.getByText('default chat')).toBeTruthy()

  fireEvent.click(screen.getByRole('button', { name: `${en.common.collapse}: default` }))

  expect(screen.queryByText('default chat')).toBeNull()
})

it('starting a search keeps the open card’s arrow (and its flip) instead of remounting it (#168313)', () => {
  const studio = agent('studio', 'default', 'Studio')
  const sessions = new Map([[agentKey(studio), [{ id: 'hit' } as SessionInfo]]])
  const view = mount([studio], {}, () => {}, '', sessions)
  const arrow = screen.getByRole('button', { name: `${en.common.collapse}: default` })
  const flip = arrow.querySelector<HTMLElement>('.portal-caret-flip')!

  expect(flip.style.transform).toBe('scaleY(-1)')
  view.rerender(groupsTree([studio], {}, () => {}, 'deploy', sessions))

  expect(screen.getByRole('button', { name: `${en.common.collapse}: default` })).toBe(arrow)
  expect(arrow.hasAttribute('disabled')).toBe(true)
  expect(flip.style.transform).toBe('scaleY(-1)')
})

it('a press on the search-held arrow’s slot does not start dragging the card (#168313)', () => {
  const studio = agent('studio', 'default', 'Studio')
  mount([studio], {}, () => {}, 'deploy', new Map([[agentKey(studio), [{ id: 'hit' } as SessionInfo]]]))
  const hold = screen.getByRole('group', { name: `${en.common.collapse}: default` })
  const dataTransfer = { effectAllowed: 'none', setData: vi.fn(), types: [] as string[] }

  expect(hold.getAttribute('tabindex')).toBe('0')
  expect(hold.getAttribute('aria-describedby')).toBeTruthy()
  // As in Chromium: the press lands on the slot, dragstart fires on the draggable heading.
  fireEvent.pointerDown(hold)
  fireEvent.dragStart(hold.closest('[data-slot="agent-heading"]')!, { dataTransfer })

  expect(dataTransfer.setData).not.toHaveBeenCalled()
})

it('a search-held agent arrow stays disabled but says why: a tip on its focusable wrapper and its description (#168313)', async () => {
  const onToggle = vi.fn()
  const studio = agent('studio', 'default', 'Studio')
  mount([studio], {}, onToggle, 'deploy', new Map([[agentKey(studio), [{ id: 'hit' } as SessionInfo]]]))

  const arrow = screen.getByRole('button', { name: `${en.common.collapse}: default` })
  const reason = en.simplifiedAgents.clearSearchToCollapse

  expect(arrow.hasAttribute('disabled')).toBe(true)
  expect(arrow.ownerDocument.getElementById(arrow.getAttribute('aria-describedby') ?? '')?.textContent).toBe(reason)

  const hold = arrow.parentElement!
  expect(hold.tabIndex).toBe(0)
  fireEvent.pointerMove(hold, { pointerType: 'mouse' })

  expect((await screen.findByRole('tooltip')).textContent).toBe(reason)
  fireEvent.click(arrow)
  expect(onToggle).not.toHaveBeenCalled()
})

it('HADESK-625: a dragstarted press that never travels still folds the machine', () => {
  const onToggle = vi.fn()
  mount([agent('studio', 'default', 'Studio')], {}, onToggle)

  const row = screen.getAllByRole('button', { name: en.shell.gatewayMenu.collapseAgentsFor('Studio') })[0]!
  const group = row.closest('[data-slot="gateway-group"]') as HTMLElement
  const dataTransfer = {
    effectAllowed: 'none',
    setData: vi.fn(),
    types: ['application/x-hermes-portal-machine']
  }

  fireEvent.pointerDown(row, { button: 0, clientX: 20, clientY: 20 })
  fireEvent.pointerMove(group, { clientX: 21, clientY: 20 })
  fireEvent.dragStart(group, { clientX: 21, clientY: 20, dataTransfer })
  fireEvent.pointerUp(row)
  fireEvent.dragEnd(group, { dataTransfer })

  expect(onToggle).toHaveBeenCalledWith(JSON.stringify(['gateway', 'studio']), true)
})

it('HADESK-625: a real pointer drag still reorders machines', () => {
  const onToggle = vi.fn()
  mount([agent('studio', 'default', 'Studio'), agent('lab', 'ops', 'Lab box')], {}, onToggle)

  const groupOf = (machine: string) =>
    screen.getByRole('group', { name: machine }).closest('[data-slot="gateway-group"]') as HTMLElement
  const studioRow = within(groupOf('Studio')).getAllByRole('button', {
    name: en.shell.gatewayMenu.collapseAgentsFor('Studio')
  })[0]!
  const dataTransfer = {
    effectAllowed: 'none',
    setData: vi.fn(),
    types: ['application/x-hermes-portal-machine']
  }

  fireEvent.pointerDown(studioRow, { button: 0, clientX: 10, clientY: 10 })
  fireEvent.pointerMove(groupOf('Studio'), { clientX: 40, clientY: 10 })
  fireEvent.dragStart(groupOf('Studio'), { clientX: 40, clientY: 10, dataTransfer })
  fireEvent.dragOver(groupOf('Lab box'), { dataTransfer })
  fireEvent.drop(groupOf('Lab box'), { dataTransfer })
  fireEvent.dragEnd(groupOf('Studio'), { dataTransfer })

  expect($portalMachineOrder.get()).toEqual(['lab', 'studio'])
  expect(onToggle).not.toHaveBeenCalled()
})

it('HADESK-625: keeps a stored machine visible when its roster entry is unreachable', () => {
  $fleetRoster.set({
    agents: [installed('studio', 'default')],
    sources: [
      source('studio'),
      { connectionId: 'lab', error: 'connect-on-demand', kind: 'remote', label: 'Lab box', reachable: false }
    ]
  } as never)

  mount([agent('studio', 'default', 'Studio')])

  expect(screen.getByRole('group', { name: 'Lab box' })).toBeTruthy()
})

it('HADESK-625: keeps a saved machine with no roster agents as a sidebar row', () => {
  $fleetRoster.set({ agents: [installed('studio', 'default')], sources: [source('studio')] } as never)
  $connectionsRegistry.set({
    connections: [
      { id: 'studio', kind: 'local', label: 'Studio', tokenPreview: null, tokenSet: false },
      { id: 'lab', kind: 'remote', label: 'Lab box', tokenPreview: null, tokenSet: false }
    ],
    primary: 'studio',
    secureTokenStorage: true,
    version: 1
  } as never)

  mount([agent('studio', 'default', 'Studio')])

  const machine = screen.getByRole('group', { name: 'Lab box' }).closest('[data-slot="gateway-group"]') as HTMLElement
  expect(within(machine).getByText(en.profiles.noProfiles)).toBeTruthy()
})

it.each([
  { cachedChat: true, scenario: 'a cached chat and a roster agent' },
  { cachedChat: false, scenario: 'only a roster source' }
])('hides a removed machine still listed by $scenario', ({ cachedChat }) => {
  const registry: DesktopConnectionsRegistry = {
    connections: [
      { id: 'studio', kind: 'local', label: 'Studio', tokenPreview: null, tokenSet: false },
      { id: 'lab', kind: 'remote', label: 'Lab box', tokenPreview: null, tokenSet: false }
    ],
    primary: 'studio',
    secureTokenStorage: true,
    version: 1
  }
  const freshRoster: DesktopAgentRoster = {
    agents: [
      { ...installed('studio', 'default'), connectionKind: 'local', connectionLabel: 'Studio', handle: 'hermes' }
    ],
    primaryConnectionId: 'studio',
    sources: [{ ...source('studio'), kind: 'local', label: 'Studio' }]
  }
  const labAgent = {
    ...installed('lab', 'ops'),
    connectionKind: 'remote' as const,
    connectionLabel: 'Lab box',
    handle: 'ops'
  }
  $apiRequestScope.set({ connectionId: 'studio', profile: 'default' })
  $connectionsRegistry.set(registry)
  $fleetRoster.set({
    ...freshRoster,
    agents: cachedChat ? [...freshRoster.agents, labAgent] : freshRoster.agents,
    sources: [...freshRoster.sources, { ...source('lab'), kind: 'remote', label: 'Lab box' }]
  })
  const sessions = cachedChat ? [makeSessionInfo({ connection_id: 'lab', id: 'lab-chat', profile: 'ops' })] : []

  const { container } = render(<LiveGroups sessions={sessions} />)
  const machines = () => container.querySelectorAll('[data-slot="gateway-group"]')
  expect(machines()).toHaveLength(2)

  act(() => $connectionsRegistry.set({ ...registry, connections: registry.connections.slice(0, 1) }))
  expect(machines()).toHaveLength(1)
  expect(screen.queryAllByRole('group', { name: 'Lab box' })).toHaveLength(0)

  act(() => $fleetRoster.set(freshRoster))
  expect(machines()).toHaveLength(1)
  expect(screen.getAllByRole('group', { name: 'Studio' }).length).toBeGreaterThan(0)
})

it('says the window\'s own machine has no agents only once it is connected', () => {
  $fleetRoster.set(null)
  $connectionsRegistry.set({
    connections: [{ id: 'studio', kind: 'local', label: 'Studio', tokenPreview: null, tokenSet: false }],
    primary: 'studio',
    secureTokenStorage: true,
    version: 1
  } as never)
  $gatewayState.set('connecting')

  mount([])
  expect(screen.getByRole('group', { name: 'Studio' })).toBeTruthy()
  expect(screen.queryByText(en.profiles.noProfiles)).toBeNull()

  act(() => $gatewayState.set('open'))
  expect(screen.getByText(en.profiles.noProfiles)).toBeTruthy()
})

it('HADESK-625: an alias listed before its canonical connection is not duplicated', () => {
  $fleetRoster.set({ agents: [installed('canonical', 'default')], sources: [source('canonical')] } as never)
  $connectionsRegistry.set({
    connections: [
      { id: 'alias', installId: 'same', kind: 'remote', label: 'Alias box', tokenPreview: null, tokenSet: false },
      {
        id: 'canonical',
        installId: 'same',
        kind: 'remote',
        label: 'Canonical box',
        tokenPreview: null,
        tokenSet: false
      }
    ],
    primary: 'studio',
    secureTokenStorage: true,
    version: 1
  } as never)

  mount([agent('canonical', 'default', 'Canonical box')])

  expect(screen.getByRole('group', { name: 'Canonical box' })).toBeTruthy()
  expect(screen.queryByRole('group', { name: 'Alias box' })).toBeNull()
})

it('HADESK-625: registry aliases collapse when the roster carries no install id', () => {
  $fleetRoster.set(null)
  $connectionsRegistry.set({
    connections: [
      { id: 'alias', installId: 'same', kind: 'remote', label: 'Alias box', tokenPreview: null, tokenSet: false },
      {
        id: 'canonical',
        installId: 'same',
        kind: 'remote',
        label: 'Canonical box',
        tokenPreview: null,
        tokenSet: false
      }
    ],
    primary: 'studio',
    secureTokenStorage: true,
    version: 1
  } as never)

  mount([agent('studio', 'default', 'Studio')])

  expect(screen.getByRole('group', { name: 'Alias box' })).toBeTruthy()
  expect(screen.queryByRole('group', { name: 'Canonical box' })).toBeNull()
})

it('HADESK-625: a roster source without an install id still matches its registry alias', () => {
  $fleetRoster.set({
    agents: [installed('studio', 'default')],
    sources: [
      source('studio'),
      { connectionId: 'lab', kind: 'remote', label: 'Lab box', reachable: false }
    ]
  } as never)
  $connectionsRegistry.set({
    connections: [
      { id: 'lab', installId: 'same', kind: 'remote', label: 'Lab box', tokenPreview: null, tokenSet: false },
      { id: 'lab-alias', installId: 'same', kind: 'remote', label: 'Lab alias', tokenPreview: null, tokenSet: false }
    ],
    primary: 'studio',
    secureTokenStorage: true,
    version: 1
  } as never)

  mount([agent('studio', 'default', 'Studio')])

  expect(screen.getByRole('group', { name: 'Lab box' })).toBeTruthy()
  expect(screen.queryByRole('group', { name: 'Lab alias' })).toBeNull()
})

it('HADESK-625: a saved machine with no agents follows the persisted machine order', () => {
  $fleetRoster.set({ agents: [installed('studio', 'default')], sources: [source('studio')] } as never)
  $connectionsRegistry.set({
    connections: [
      { id: 'studio', kind: 'local', label: 'Studio', tokenPreview: null, tokenSet: false },
      { id: 'lab', kind: 'remote', label: 'Lab box', tokenPreview: null, tokenSet: false }
    ],
    primary: 'studio',
    secureTokenStorage: true,
    version: 1
  } as never)
  $portalMachineOrder.set(['lab', 'studio'])

  const view = mount([agent('studio', 'default', 'Studio')])
  const headings = () =>
    [...view.container.querySelectorAll('[data-slot="gateway-heading"]')].map(heading =>
      heading.getAttribute('aria-label')
    )

  expect(headings()).toEqual(['Lab box', 'Studio'])

  act(() => $portalMachineOrder.set(['studio', 'lab']))
  expect(headings()).toEqual(['Studio', 'Lab box'])
})

it('HADESK-625: search under a status filter draws only matching machines', () => {
  mount(
    [agent('studio', 'default', 'Studio'), agent('lab', 'ops', 'Lab box')],
    {},
    () => {},
    'default',
    new Map(),
    'studio',
    true
  )

  expect(screen.getByRole('group', { name: 'Studio' })).toBeTruthy()
  expect(screen.queryByRole('group', { name: 'Lab box' })).toBeNull()
})

it('HADESK-625: keeps a filter-emptied machine visible with a one-click reset', () => {
  $sidebarStatusFilter.set(['draft'])

  mount([agent('studio', 'default', 'Studio')], {}, () => {}, '', new Map(), 'studio', true)

  expect(screen.getByRole('group', { name: 'Studio' })).toBeTruthy()
  expect(screen.getByText(en.sidebar.noFilterMatches)).toBeTruthy()

  fireEvent.click(screen.getByRole('button', { name: en.sidebar.filter.resetToDefaults }))

  expect($sidebarStatusFilter.get()).toEqual([])
})

it('takes the main chat from an agent + when main is empty', () => {
  mount([agent('alpha', 'research', 'Alpha')])

  fireEvent.click(screen.getByRole('button', { name: 'New chat with this agent: research' }))

  expect(onNewSessionSplit).not.toHaveBeenCalled()
  expect(profile.newSessionInAgent).toHaveBeenCalledWith({ connectionId: 'alpha', profile: 'research' })
})

/** One chat zone the new-session drag resolver can hit, outside React's container so mounting stays intact. */
function mountDragZone() {
  const zone = window.document.createElement('div')

  zone.dataset.treeGroup = 'g1'
  zone.getBoundingClientRect = () =>
    ({ bottom: 600, height: 600, left: 0, right: 800, top: 0, width: 800, x: 0, y: 0, toJSON: () => ({}) }) as DOMRect
  window.document.body.appendChild(zone)

  return zone
}

/** Press on `source`, travel to (x, y), release. The release flushes the pending move synchronously. */
function dragTo(source: HTMLElement, x: number, y: number) {
  fireEvent.pointerDown(source, { button: 0, clientX: 10, clientY: 10 })
  window.dispatchEvent(new MouseEvent('pointermove', { bubbles: true, clientX: x, clientY: y }))
  window.dispatchEvent(new MouseEvent('pointerup', { bubbles: true, clientX: x, clientY: y }))
}

it('drags an agent + onto a pane edge to split with that agent’s route (HADESK-418)', () => {
  const zone = mountDragZone()

  try {
    mount([agent('studio', 'default', 'Studio'), agent('lab', 'ops', 'Lab box')])
    const button = screen.getByRole('button', { name: 'New chat with this agent: ops' })

    dragTo(button, 790, 300)

    expect(onNewSessionSplit).toHaveBeenCalledExactlyOnceWith('right', {
      anchor: 'workspace',
      before: undefined,
      profile: 'ops',
      route: { connectionId: 'lab', profile: 'ops' }
    })

    // The click a release synthesizes must not also start the plain new chat.
    fireEvent.click(button)
    expect(onNewSessionSplit).toHaveBeenCalledOnce()
    expect(profile.newSessionInAgent).not.toHaveBeenCalled()
  } finally {
    zone.remove()
  }
})

it('keeps a sub-threshold agent + press a normal new chat click (HADESK-418)', () => {
  mount([agent('alpha', 'research', 'Alpha')])
  const button = screen.getByRole('button', { name: 'New chat with this agent: research' })

  fireEvent.pointerDown(button, { button: 0, clientX: 10, clientY: 10 })
  window.dispatchEvent(new MouseEvent('pointermove', { bubbles: true, clientX: 12, clientY: 10 }))
  window.dispatchEvent(new MouseEvent('pointerup', { bubbles: true, clientX: 12, clientY: 10 }))
  fireEvent.click(button)

  expect(onNewSessionSplit).not.toHaveBeenCalled()
  expect(profile.newSessionInAgent).toHaveBeenCalledWith({ connectionId: 'alpha', profile: 'research' })
})

it('stacks an agent + into a new tab once main already holds a chat', () => {
  $selectedStoredSessionId.set('open-chat')
  mount([agent('alpha', 'research', 'Alpha')])

  fireEvent.click(screen.getByRole('button', { name: 'New chat with this agent: research' }))

  expect(onNewSessionSplit).toHaveBeenCalledExactlyOnceWith('center', {
    profile: 'research',
    route: { connectionId: 'alpha', profile: 'research' }
  })
  expect(profile.newSessionInAgent).not.toHaveBeenCalled()
})

it('replaces the main chat in Simple mode even when it already holds a chat', () => {
  previewInterfaceMode('simple')
  $selectedStoredSessionId.set('open-chat')
  mount([agent('alpha', 'research', 'Alpha')])

  fireEvent.click(screen.getByRole('button', { name: 'New chat with this agent: research' }))

  expect(onNewSessionSplit).not.toHaveBeenCalled()
  expect(profile.newSessionInAgent).toHaveBeenCalledWith({ connectionId: 'alpha', profile: 'research' })
})

it('opens a new tab from touch menu "New chat" when main is occupied in Advanced mode and replaces main in Simple mode (#166495)', async () => {
  const originalMatchMedia = Object.getOwnPropertyDescriptor(window, 'matchMedia')
  Object.defineProperty(window, 'matchMedia', {
    configurable: true,
    value: (query: string) => ({
      addEventListener: () => {},
      matches: query === TOUCH_POINTER_QUERY,
      media: query,
      removeEventListener: () => {}
    })
  })

  try {
    $selectedStoredSessionId.set('open-chat')
    mount([agent('alpha', 'research', 'Alpha')])
    fireEvent.pointerDown(screen.getByRole('button', { name: 'Agent actions: research · Alpha' }), {
      button: 0,
      ctrlKey: false
    })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'New chat with this agent' }))

    expect(onNewSessionSplit).toHaveBeenCalledExactlyOnceWith('center', {
      profile: 'research',
      route: { connectionId: 'alpha', profile: 'research' }
    })
    expect(profile.newSessionInAgent).not.toHaveBeenCalled()

    cleanup()
    onNewSessionSplit.mockReset()
    previewInterfaceMode('simple')
    mount([agent('alpha', 'research', 'Alpha')])
    fireEvent.pointerDown(screen.getByRole('button', { name: 'Agent actions: research · Alpha' }), {
      button: 0,
      ctrlKey: false
    })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'New chat with this agent' }))

    expect(onNewSessionSplit).not.toHaveBeenCalled()
    expect(profile.newSessionInAgent).toHaveBeenCalledWith({ connectionId: 'alpha', profile: 'research' })
  } finally {
    if (originalMatchMedia) {
      Object.defineProperty(window, 'matchMedia', originalMatchMedia)
    } else {
      Reflect.deleteProperty(window, 'matchMedia')
    }
  }
})

it('still stacks an agent + on a ⌘/⌃-click in Simple mode', () => {
  previewInterfaceMode('simple')
  mount([agent('alpha', 'research', 'Alpha')])

  fireEvent.click(screen.getByRole('button', { name: 'New chat with this agent: research' }), { ctrlKey: true })

  expect(onNewSessionSplit).toHaveBeenCalledExactlyOnceWith('center', {
    profile: 'research',
    route: { connectionId: 'alpha', profile: 'research' }
  })
  expect(profile.newSessionInAgent).not.toHaveBeenCalled()
})

it('always stacks an agent + into a new tab on a ⌘/⌃-click, even with an empty main', () => {
  mount([agent('alpha', 'research', 'Alpha')])
  fireEvent.click(screen.getByRole('button', { name: 'New chat with this agent: research' }), { ctrlKey: true })

  expect(onNewSessionSplit).toHaveBeenCalledExactlyOnceWith('center', {
    profile: 'research',
    route: { connectionId: 'alpha', profile: 'research' }
  })

  cleanup()
  onNewSessionSplit.mockReset()
  mount([agent('alpha', 'research', 'Alpha')])
  fireEvent.click(screen.getByRole('button', { name: 'New chat with this agent: research' }), { metaKey: true })

  expect(onNewSessionSplit).toHaveBeenCalledExactlyOnceWith('center', {
    profile: 'research',
    route: { connectionId: 'alpha', profile: 'research' }
  })
  expect(profile.newSessionInAgent).not.toHaveBeenCalled()
})

it('counts non-hidden listed agents on a folded machine, never its chats', () => {
  const listed = [agent('studio', 'default', 'Studio'), agent('studio', 'ops', 'Studio')]
  $hiddenSidebarAgents.set([agentKey(listed[1]!)])
  const chats = new Map([[agentKey(listed[0]!), [{}, {}, {}] as unknown as SessionInfo[]]])

  mount(listed, { [JSON.stringify(['gateway', 'studio'])]: false }, () => {}, '', chats)
  expect(screen.getByText('1 agent')).toBeTruthy()
  expect(screen.queryByText('2 agents')).toBeNull()

  cleanup()
  mount(listed)
  expect(screen.queryByText('1 agent')).toBeNull()
})

it('keeps agent and chat context menus separate from the device dropdown', async () => {
  mount([agent('studio', 'default', 'Studio')])

  const agentCard = screen.getByRole('group', { name: 'default · Studio' })
  fireEvent.contextMenu(agentCard.querySelector('[data-slot="agent-heading"]')!)
  expect(await screen.findByRole('menu')).toBeTruthy()
  expect(screen.queryByRole('dialog')).toBeNull()

  cleanup()
  mount([agent('studio', 'default', 'Studio')])
  fireEvent.contextMenu(screen.getByRole('group', { name: 'Studio' }))
  expect(await screen.findByRole('dialog')).toBeTruthy()
})

it('makes the agent on the row’s machine while another machine’s agent is in front', () => {
  mount([agent('studio', 'default', 'Studio'), agent('lab', 'ops', 'Lab box')])
  // An agent of Lab box in front: requests are scoped to it.
  $apiRequestScope.set({ connectionId: 'lab', profile: 'ops' })

  fireEvent.click(newAgentOn('Studio'))

  expect(newAgentTarget(onNewAgent.mock.lastCall?.[0]).owner).toEqual({ connectionId: 'studio', profile: 'default' })
})

it('borrows only an installed agent of the machine, and waits where it knows none', () => {
  // Lab box is listed for a chat of a profile it no longer has; its roster names another.
  mount([agent('studio', 'default', 'Studio'), agent('lab', 'aaa-gone', 'Lab box')])
  fireEvent.click(newAgentOn('Lab box'))
  expect(onNewAgent).toHaveBeenLastCalledWith({ connectionId: 'lab', profile: 'ops' })

  cleanup()
  onNewAgent.mockReset()
  $fleetRoster.set({ agents: [installed('studio', 'default')], sources: [source('studio'), source('lab')] } as never)
  mount([agent('studio', 'default', 'Studio'), agent('lab', 'aaa-gone', 'Lab box')])
  fireEvent.click(newAgentOn('Lab box'))

  expect(newAgentOn('Lab box').getAttribute('aria-disabled')).toBe('true')
  expect(onNewAgent).not.toHaveBeenCalled()
})

it('passes over an agent the machine lists but does not serve', () => {
  $fleetRoster.set({
    agents: [
      { ...installed('lab', 'default'), reachable: false },
      installed('lab', 'ops'),
      installed('studio', 'default')
    ],
    sources: [source('studio'), source('lab')]
  } as never)
  mount([agent('studio', 'default', 'Studio'), agent('lab', 'ops', 'Lab box')])

  fireEvent.click(newAgentOn('Lab box'))

  expect(onNewAgent).toHaveBeenLastCalledWith({ connectionId: 'lab', profile: 'ops' })
})

it('reads this window’s own machine from its profile list where there is no roster', () => {
  $fleetRoster.set(null)
  profile.$profiles.set([{ name: 'default' }] as never)
  mount([agent('studio', 'default', 'Studio')])

  fireEvent.click(newAgentOn('Studio'))

  expect(onNewAgent).toHaveBeenLastCalledWith({ connectionId: 'studio', profile: 'default' })
})

it('reads a live Screen only for the agents of this window’s machine', () => {
  mount([agent('studio', 'default', 'Studio'), agent('lab', 'ops', 'Lab box')])

  expect(screen.getAllByTestId('screen-row').map(row => row.dataset.agent)).toEqual(['default'])
})

it('keeps that to the machine the list was read from while another machine’s agent is in front', () => {
  // Lab box is the active connection; the list's owner, Studio, is still whose agents are listed here.
  $connection.set({ connectionId: 'lab' } as never)
  mount([agent('studio', 'default', 'Studio'), agent('lab', 'ops', 'Lab box')])

  expect(screen.getAllByTestId('screen-row').map(row => row.dataset.agent)).toEqual(['default'])
})

it('reads no Screen for an agent whose card is folded', () => {
  const studio = agent('studio', 'default', 'Studio')
  mount([studio], { [agentKey(studio)]: false })

  expect(screen.queryByTestId('screen-row')).toBeNull()
})

it('HADESK-234: shows Loading… instead of No chats yet while a secondary gateway is hydrating its sessions', async () => {
  const { clearSecondaryConnectionsHydrating, markSecondaryConnectionsHydrating } =
    await import('@/store/gateway-kept-routes')
  markSecondaryConnectionsHydrating(['lab'])

  try {
    mount([agent('studio', 'default', 'Studio'), agent('lab', 'ops', 'Lab box')])
    expect(screen.getByText('Loading…')).toBeTruthy()
    expect(screen.getAllByText('No chats yet')).toHaveLength(1)
  } finally {
    clearSecondaryConnectionsHydrating()
  }
})

it('HADESK-334: states the matching count during a search, never the backend profile total', () => {
  $sessionProfilesUsage.set({ ops: { sessions: 7 } } as never)
  mount([agent('studio', 'ops', 'Studio')], {}, () => {}, 'ops')

  expect(screen.getByText('No chats yet')).toBeTruthy()
  expect(screen.queryByText('7 chats')).toBeNull()
})

it('never counts an open unsent draft as one of the agent’s chats', () => {
  const one = agent('studio', 'ops', 'Studio')
  const chats = new Map([
    [agentKey(one), [{ id: 'draft', provisional: true } as SessionInfo, { id: 'real-1' } as SessionInfo]]
  ])

  mount([one], {}, () => {}, '', chats)

  expect(screen.getByText('1 chat')).toBeTruthy()
  expect(screen.queryByText('2 chats')).toBeNull()
})

it('HADESK-334: hides an all-hidden machine heading while keeping its Hidden agents recovery', () => {
  const studio = agent('studio', 'default', 'Studio')
  const lab = agent('lab', 'ops', 'Lab box')
  $hiddenSidebarAgents.set([agentKey(lab)])
  $hiddenSidebarAgentsExpanded.set(true)

  mount([studio, lab])

  expect(screen.getByRole('group', { name: 'Studio' })).toBeTruthy()
  expect(screen.queryByRole('group', { name: 'Lab box' })).toBeNull()

  fireEvent.click(screen.getByRole('button', { name: 'Show: ops · Lab box' }))
  expect(screen.getByRole('group', { name: 'Lab box' })).toBeTruthy()
})

it('HADESK-334: keeps all-hidden machines out of the Move up / Move down order', async () => {
  const ghost = agent('ghost', 'ops', 'Ghost box')
  $hiddenSidebarAgents.set([agentKey(ghost)])
  mount([ghost, agent('studio', 'default', 'Studio'), agent('lab', 'ops', 'Lab box')])

  fireEvent.contextMenu(screen.getByRole('group', { name: 'Studio' }))

  const up = await screen.findByRole('button', { name: en.sidebar.gatewayGroups.moveUp })
  expect(up.hasAttribute('disabled')).toBe(true)
  expect(
    screen.getByRole('button', { name: en.sidebar.gatewayGroups.moveDown }).hasAttribute('disabled')
  ).toBe(false)
})

describe('Bot Mode roster sections', () => {
  const filed = (connectionId: string, profile: string, sectionId: string) => ({
    [`${connectionId}::${profile}`]: { sectionId }
  })

  /** Each section heading inside a machine with the agents under it, in render order. */
  const sectionsShown = () =>
    [...window.document.querySelectorAll<HTMLElement>('.portal-agent-section')].map(section => [
      section.getAttribute('aria-label'),
      ...[...section.querySelectorAll('[data-slot="agent-group"]')].map(card => card.getAttribute('aria-label'))
    ])

  afterEach(() => {
    $botSections.set([])
    $botMeta.set({})
    // Here rather than at a test's end: a test that fails before its end must not leave its rows.
    $lastRoster.set([])
  })

  it('groups a machine’s agents under its sections in their stored order, unfiled last, and folds one', () => {
    $botSections.set([
      { id: 'w', name: 'Writing' },
      { id: 'r', name: 'Research' }
    ])
    $botMeta.set({ ...filed('studio', 'research', 'r'), ...filed('studio', 'drafts', 'w') })
    const agents = [
      agent('studio', 'default', 'Studio'),
      agent('studio', 'drafts', 'Studio'),
      agent('studio', 'research', 'Studio'),
      agent('lab', 'ops', 'Lab box')
    ]
    const onToggle = vi.fn()

    mount(agents, { [JSON.stringify(['section', 'studio', 'r'])]: false }, onToggle)

    expect(sectionsShown()).toEqual([
      ['Writing', 'drafts · Studio'],
      ['Research'],
      // The Bots plugin's own "Unassigned" label (its locale bundle is not registered here).
      [expect.stringMatching(/unassigned/i), 'default · Studio']
    ])
    // Lab box files nothing: its agents stay a plain list, with no lone Unassigned heading.
    expect(screen.getByRole('group', { name: 'ops · Lab box' }).closest('.portal-agent-section')).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: 'Research' }))
    expect(onToggle).toHaveBeenCalledWith(JSON.stringify(['section', 'studio', 'r']), false)
  })

  it('files the window machine’s agents by its own unscoped roster rows when there is no fleet union', () => {
    // A single named connection: the profile list and the roster rows come from `studio`, unscoped.
    $apiRequestScope.set({ connectionId: 'studio', profile: 'default' })
    $lastRoster.set([{ name: 'drafts' }, { name: 'default' }])
    $botMeta.set({ drafts: { sectionId: 'w' } })
    $botSections.set([{ id: 'w', name: 'Writing' }])

    // The classic pane, rendered, files the same rows the same way.
    const { renderUserSections } = rosterSectionRenderers({
      allMeta: $botMeta.get(),
      b: botsText(),
      dragging: null,
      groupRooms: {},
      renderBotRow: bot => <i key={bot.name}>{bot.name}</i>,
      renderGroupRow: () => null,
      roster: $lastRoster.get(),
      rosterSectionCollapsed: () => false,
      setSectionDialog: () => {},
      sortedGroupRows: [],
      toggleRosterSection: () => {},
      userSections: $botSections.get()
    })
    const classic = render(
      <RootTooltipProvider>{renderUserSections($lastRoster.get().map(bot => ({ bot })))}</RootTooltipProvider>
    )
    expect(
      [...classic.container.querySelectorAll('[data-slot="bots-section"]')].map(block =>
        [...block.querySelectorAll('i')].map(row => row.textContent)
      )
    ).toEqual([['drafts'], ['default']])
    classic.unmount()
    mount([
      agent('studio', 'default', 'Studio'),
      agent('studio', 'drafts', 'Studio'),
      agent('lab', 'drafts', 'Lab box')
    ])

    expect(sectionsShown()).toEqual([
      ['Writing', 'drafts · Studio'],
      [expect.stringMatching(/unassigned/i), 'default · Studio']
    ])
    // Lab box's same-named agent never borrows Studio's row: nothing filed there, a plain list.
    expect(screen.getByRole('group', { name: 'drafts · Lab box' }).closest('.portal-agent-section')).toBeNull()
    $lastRoster.set([])
  })

  it('files under the row the list groups by on a single named connection: menu and list agree', async () => {
    $apiRequestScope.set({ connectionId: 'studio', profile: 'default' })
    $lastRoster.set([{ name: 'drafts' }, { name: 'default' }])
    $botMeta.set({ drafts: { sectionId: 'w' } })
    $botSections.set([
      { id: 'w', name: 'Writing' },
      { id: 'o', name: 'Ops' }
    ])
    mount([agent('studio', 'default', 'Studio'), agent('studio', 'drafts', 'Studio')])
    expect(sectionsShown()[0]).toEqual(['Writing', 'drafts · Studio'])

    fireEvent.pointerDown(screen.getByRole('button', { name: 'Agent actions: drafts · Studio' }), {
      button: 0,
      ctrlKey: false
    })
    fireEvent.click(await screen.findByRole('menuitem', { name: /move to section/i }))
    // The menu knows where the list shows the agent: that section is marked, and it can be left.
    expect((await screen.findByRole('menuitem', { name: 'Writing' })).hasAttribute('data-disabled')).toBe(true)
    expect(screen.getByRole('menuitem', { name: /remove from section/i })).toBeTruthy()

    fireEvent.click(screen.getByRole('menuitem', { name: 'Ops' }))
    await waitFor(() => expect(sectionsShown()).toContainEqual(['Ops', 'drafts · Studio']))
    $lastRoster.set([])
  })

  it('files an agent another profile serves by its own row, apart from that profile, as classic does', async () => {
    $botSections.set([
      { id: 'r', name: 'Research' },
      { id: 'w', name: 'Writing' }
    ])
    // Lab box lists `research`, which its `default` profile serves; classic files the two rows apart.
    $lastRoster.set([
      { name: 'research', connectionId: 'lab', sourceScoped: true, targetProfile: 'default' },
      { name: 'default', connectionId: 'lab', sourceScoped: true }
    ])
    $botMeta.set({ ...filed('lab', 'research', 'r'), ...filed('lab', 'default', 'w') })
    mount([{ ...agent('lab', 'research', 'Lab box'), targetProfile: 'default' }, agent('lab', 'default', 'Lab box')])

    expect(sectionsShown()).toEqual([
      ['Research', 'research · Lab box'],
      ['Writing', 'default · Lab box']
    ])

    fireEvent.pointerDown(screen.getByRole('button', { name: 'Agent actions: research · Lab box' }), {
      button: 0,
      ctrlKey: false
    })
    fireEvent.click(await screen.findByRole('menuitem', { name: /move to section/i }))
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Writing' }))
    await waitFor(() => expect($botMeta.get()['lab::research']).toMatchObject({ sectionId: 'w' }))
    // The profile serving it stays where it was filed.
    expect($botMeta.get()['lab::default']).toEqual({ sectionId: 'w' })
    $lastRoster.set([])
  })

  it('makes a first section from the menu’s New section… and leaves it with Remove from section', async () => {
    // A single named connection, where the menu's Screen row and the row the list groups by differ.
    $apiRequestScope.set({ connectionId: 'studio', profile: 'default' })
    $lastRoster.set([{ name: 'drafts' }, { name: 'default' }])
    mount([agent('studio', 'default', 'Studio'), agent('studio', 'drafts', 'Studio')])
    render(<PortalBotAgentDialogs />)

    const openMoveTo = async (name: string) => {
      fireEvent.pointerDown(screen.getByRole('button', { name: `Agent actions: ${name}` }), {
        button: 0,
        ctrlKey: false
      })
      fireEvent.click(await screen.findByRole('menuitem', { name: /move to section/i }))
    }

    // No section yet: New section… is how the first one gets made, and it files the agent.
    await openMoveTo('drafts · Studio')
    fireEvent.click(await screen.findByRole('menuitem', { name: /new section/i }))
    fireEvent.change(await screen.findByRole('textbox'), { target: { value: 'Clients' } })
    fireEvent.click(screen.getByRole('button', { name: /create/i }))
    await waitFor(() =>
      expect(sectionsShown()).toEqual([
        ['Clients', 'drafts · Studio'],
        [expect.stringMatching(/unassigned/i), 'default · Studio']
      ])
    )

    await openMoveTo('drafts · Studio')
    fireEvent.click(await screen.findByRole('menuitem', { name: /remove from section/i }))
    // Nothing on Studio is filed any more: a plain list again.
    await waitFor(() => expect(sectionsShown()).toEqual([]))
  })

  it('holds a folded section open while searching, so the agents in it are still found', () => {
    $botSections.set([{ id: 'w', name: 'Writing' }])
    $botMeta.set(filed('studio', 'drafts', 'w'))
    const agents = [agent('studio', 'default', 'Studio'), agent('studio', 'drafts', 'Studio')]
    const folded = { [JSON.stringify(['section', 'studio', 'w'])]: false }

    mount(agents, folded)
    expect(sectionsShown()).toEqual([['Writing'], [expect.stringMatching(/unassigned/i), 'default · Studio']])
    cleanup()

    mount(agents, folded, () => {}, 'draf')
    expect(sectionsShown()).toEqual([['Writing', 'drafts · Studio']])
  })

  it('offers Move up and Move down only within the agent’s own section', async () => {
    $botSections.set([{ id: 'w', name: 'Writing' }])
    $botMeta.set({ ...filed('studio', 'drafts', 'w'), ...filed('studio', 'research', 'w') })
    mount([
      agent('studio', 'default', 'Studio'),
      agent('studio', 'drafts', 'Studio'),
      agent('studio', 'research', 'Studio')
    ])

    fireEvent.pointerDown(screen.getByRole('button', { name: 'Agent actions: drafts · Studio' }), {
      button: 0,
      ctrlKey: false
    })
    // First in Writing, though second on its machine: nothing above it to swap with.
    const up = await screen.findByRole('menuitem', { name: en.sidebar.gatewayGroups.moveUp })
    expect(up.hasAttribute('data-disabled')).toBe(true)
    expect(
      screen.getByRole('menuitem', { name: en.sidebar.gatewayGroups.moveDown }).hasAttribute('data-disabled')
    ).toBe(false)
  })

  /** The whole rendered list, with generated ids normalised, and the open agent menu's entries. */
  const surfaceOf = (agents: SimplifiedAgent[]) => {
    const view = mount(agents)
    const html = view.container.innerHTML.replace(/_r_[a-z0-9]+_/g, '_id_').replace(/radix-[^" ]+/g, 'radix-id')
    fireEvent.pointerDown(screen.getByRole('button', { name: /Agent actions: drafts · Studio/ }), {
      button: 0,
      ctrlKey: false
    })
    const menu = [...screen.getByRole('menu').querySelectorAll('[role^="menuitem"]')].map(item => item.textContent)
    view.unmount()
    cleanup()

    return { html, menu }
  }

  it('changes nothing but the agent menu’s Move to section while Bot Mode is on and no section exists', () => {
    const agents = [agent('studio', 'default', 'Studio'), agent('studio', 'drafts', 'Studio')]
    const unfiled = surfaceOf(agents)

    // Membership with no section to show: the list is the plain list, byte for byte.
    $botMeta.set(filed('studio', 'drafts', 'w'))
    const filedNoSections = surfaceOf(agents)

    expect(filedNoSections.html).toBe(unfiled.html)
    expect(filedNoSections.html).not.toContain('portal-agent-section')

    // Against an independent baseline, Bot Mode off: the same list once the Screen rows (Bot Mode's
    // own, on main too) are taken out, so a new Bot-Mode-only control in the list is noticed.
    botMode.loaded = false
    const off = surfaceOf(agents)
    botMode.loaded = true
    expect(filedNoSections.html.replace(/<i data-agent="[^"]*" data-testid="screen-row"><\/i>/g, '')).toBe(off.html)
    expect(filedNoSections.menu).toEqual(unfiled.menu)
  })

  it('shows nothing new with Bot Mode off, even with stale section data', () => {
    botMode.loaded = false
    const agents = [agent('studio', 'default', 'Studio'), agent('studio', 'drafts', 'Studio')]

    try {
      const clean = surfaceOf(agents)
      $botSections.set([{ id: 'w', name: 'Writing' }])
      $botMeta.set(filed('studio', 'drafts', 'w'))
      const stale = surfaceOf(agents)

      expect(stale).toEqual(clean)
      expect(stale.html).not.toContain('portal-agent-section')
      expect(stale.menu).not.toContain('Move to section')
    } finally {
      botMode.loaded = true
    }
  })

  it('sorts a pinned agent to the top of its own section without leaving it', async () => {
    $botSections.set([{ id: 'w', name: 'Writing' }])
    $lastRoster.set([
      { connectionId: 'studio', name: 'default', sourceScoped: true },
      { connectionId: 'studio', name: 'drafts', sourceScoped: true },
      { connectionId: 'studio', name: 'research', sourceScoped: true }
    ])
    $botMeta.set({ ...filed('studio', 'drafts', 'w'), ...filed('studio', 'research', 'w') })

    mount([
      agent('studio', 'default', 'Studio'),
      agent('studio', 'drafts', 'Studio'),
      agent('studio', 'research', 'Studio')
    ])

    expect(sectionsShown()).toEqual([
      ['Writing', 'drafts · Studio', 'research · Studio'],
      [expect.stringMatching(/unassigned/i), 'default · Studio']
    ])

    const heading = within(screen.getByRole('group', { name: 'research · Studio' }))
      .getByRole('button', { name: /actions:/i })
      .closest('[data-slot="agent-heading"]')!

    fireEvent.contextMenu(heading)
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Pin to top' }))

    await waitFor(() =>
      expect(sectionsShown()).toEqual([
        ['Writing', 'research · Studio', 'drafts · Studio'],
        [expect.stringMatching(/unassigned/i), 'default · Studio']
      ])
    )

    fireEvent.contextMenu(heading)
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Unpin' }))

    await waitFor(() =>
      expect(sectionsShown()).toEqual([
        ['Writing', 'drafts · Studio', 'research · Studio'],
        [expect.stringMatching(/unassigned/i), 'default · Studio']
      ])
    )
  })
})

it.each(['ops', 'nightly'])('pins and unpins the %s roster row in its own machine group', async name => {
  $lastRoster.set([
    { connectionId: 'studio', name, sourceScoped: true, targetProfile: 'ops' },
    { connectionId: 'lab', name: 'ops', sourceScoped: true }
  ])
  mount([
    agent('studio', 'default', 'Studio'),
    agent('studio', 'ops', 'Studio'),
    agent('lab', 'default', 'Lab box'),
    agent('lab', 'ops', 'Lab box')
  ])

  const order = () => screen.getAllByRole('group', { name: / · / }).map(row => row.getAttribute('aria-label'))

  const heading = (machine: string) =>
    within(screen.getByRole('group', { name: `ops · ${machine}` }))
      .getByRole('button', { name: /actions:/i })
      .closest('[data-slot="agent-heading"]')!

  const initial = ['default · Studio', 'ops · Studio', 'default · Lab box', 'ops · Lab box']

  expect(order()).toEqual(initial)

  fireEvent.contextMenu(heading('Studio'))
  fireEvent.click(await screen.findByRole('menuitem', { name: 'Pin to top' }))

  await waitFor(() => expect($botMeta.get()[`studio::${name}`]?.pinned).toBe(true))

  expect(order()).toEqual(['ops · Studio', 'default · Studio', 'default · Lab box', 'ops · Lab box'])

  fireEvent.contextMenu(heading('Studio'))
  fireEvent.click(await screen.findByRole('menuitem', { name: 'Unpin' }))

  await waitFor(() => expect($botMeta.get()[`studio::${name}`]?.pinned).toBe(false))
  expect(order()).toEqual(initial)
})

it('keeps Move up, Move down, and drag-drop inside the pinned or unpinned run', async () => {
  const alpha = agent('studio', 'alpha', 'Studio')
  const beta = agent('studio', 'beta', 'Studio')
  const gamma = agent('studio', 'gamma', 'Studio')
  const delta = agent('studio', 'delta', 'Studio')

  $lastRoster.set([
    { connectionId: 'studio', name: 'alpha', sourceScoped: true },
    { connectionId: 'studio', name: 'beta', sourceScoped: true },
    { connectionId: 'studio', name: 'gamma', sourceScoped: true },
    { connectionId: 'studio', name: 'delta', sourceScoped: true }
  ])
  $botMeta.set({
    'studio::delta': { pinned: true },
    'studio::gamma': { pinned: true }
  })

  mount([alpha, beta, gamma, delta])

  const order = () => screen.getAllByRole('group', { name: / · / }).map(row => row.getAttribute('aria-label'))
  const headingOf = (name: string) =>
    within(screen.getByRole('group', { name: `${name} · Studio` }))
      .getByRole('button', { name: /actions:/i })
      .closest('[data-slot="agent-heading"]')!

  expect(order()).toEqual(['gamma · Studio', 'delta · Studio', 'alpha · Studio', 'beta · Studio'])

  // First unpinned agent: Move up is disabled across the pin boundary; Move down reorders unpinned peers.
  fireEvent.contextMenu(headingOf('alpha'))
  const alphaUp = await screen.findByRole('menuitem', { name: en.sidebar.gatewayGroups.moveUp })
  const alphaDown = screen.getByRole('menuitem', { name: en.sidebar.gatewayGroups.moveDown })
  expect(alphaUp.hasAttribute('data-disabled')).toBe(true)
  expect(alphaDown.hasAttribute('data-disabled')).toBe(false)
  fireEvent.click(alphaDown)
  expect($portalAgentOrderByMachine.get().studio).toEqual([agentKey(beta), agentKey(alpha)])

  // Last pinned agent: Move down is disabled across the pin boundary; Move up reorders pinned peers.
  $portalAgentOrderByMachine.set({})
  fireEvent.contextMenu(headingOf('delta'))
  const deltaUp = await screen.findByRole('menuitem', { name: en.sidebar.gatewayGroups.moveUp })
  const deltaDown = screen.getByRole('menuitem', { name: en.sidebar.gatewayGroups.moveDown })
  expect(deltaUp.hasAttribute('data-disabled')).toBe(false)
  expect(deltaDown.hasAttribute('data-disabled')).toBe(true)
  fireEvent.click(deltaUp)
  expect($portalAgentOrderByMachine.get().studio).toEqual([agentKey(delta), agentKey(gamma)])

  // Dragging across the pin boundary does nothing; dragging within a run reorders that run.
  $portalAgentOrderByMachine.set({})
  const makeDrag = () => ({
    effectAllowed: 'none',
    setData: vi.fn(),
    types: ['application/x-hermes-portal-agent']
  })
  const crossDrag = makeDrag()
  fireEvent.dragStart(headingOf('alpha'), { dataTransfer: crossDrag })
  fireEvent.dragOver(headingOf('delta'), { dataTransfer: crossDrag })
  expect(headingOf('delta').getAttribute('data-drop-hover')).toBeNull()
  fireEvent.drop(headingOf('delta'), { dataTransfer: crossDrag })
  fireEvent.dragEnd(headingOf('alpha'))
  expect($portalAgentOrderByMachine.get()).toEqual({})

  const pinnedDrag = makeDrag()
  fireEvent.dragStart(headingOf('delta'), { dataTransfer: pinnedDrag })
  fireEvent.dragOver(headingOf('gamma'), { dataTransfer: pinnedDrag })
  expect(headingOf('gamma').getAttribute('data-drop-hover')).toBe('true')
  fireEvent.drop(headingOf('gamma'), { dataTransfer: pinnedDrag })
  fireEvent.dragEnd(headingOf('delta'))
  expect($portalAgentOrderByMachine.get().studio).toEqual([agentKey(delta), agentKey(gamma)])

  // A sole pinned agent has no movable peer in its pinned run, so Move up / Move down are omitted.
  cleanup()
  $portalAgentOrderByMachine.set({})
  $botMeta.set({ 'studio::gamma': { pinned: true } })
  mount([alpha, beta, gamma])

  fireEvent.contextMenu(headingOf('gamma'))
  await screen.findByRole('menuitem', { name: 'Unpin' })
  expect(screen.queryByRole('menuitem', { name: en.sidebar.gatewayGroups.moveUp })).toBeNull()
  expect(screen.queryByRole('menuitem', { name: en.sidebar.gatewayGroups.moveDown })).toBeNull()
})

it('HADESK-436: reopening a machine keeps each agent open or closed and its selected chat intact', () => {
  const first = agent('studio', 'default', 'Studio')
  const second = agent('studio', 'ops', 'Studio')
  render(<StatefulGroups many={[first, second]} />)

  const collapse = en.shell.gatewayMenu.collapseAgentsFor('Studio')
  const expand = en.shell.gatewayMenu.expandAgentsFor('Studio')

  expect(screen.getByRole('button', { name: `${en.common.collapse}: default` }).getAttribute('aria-expanded')).toBe(
    'true'
  )
  expect(screen.getByText('default chat').getAttribute('aria-current')).toBe('page')

  fireEvent.click(screen.getByRole('button', { name: `${en.common.collapse}: ops` }))

  expect(screen.queryByText('ops chat')).toBeNull()

  fireEvent.click(screen.getAllByRole('button', { name: collapse })[0]!)
  expect(screen.queryByText('default chat')).toBeNull()

  fireEvent.click(screen.getAllByRole('button', { name: expand })[0]!)

  expect(screen.getByText('default chat').getAttribute('aria-current')).toBe('page')
  expect(screen.queryByText('ops chat')).toBeNull()
  expect(screen.getByRole('button', { name: `${en.common.collapse}: default` }).getAttribute('aria-expanded')).toBe(
    'true'
  )
  expect(screen.getByRole('button', { name: `${en.common.expand}: ops` }).getAttribute('aria-expanded')).toBe('false')
})

it('HADESK-861: marks the agent row aria-current="page" only while its canonical Bot Chat is the focused tab', () => {
  const bot = agent('studio', 'default', 'Studio')
  const view = mount([bot])
  const heading = () => view.container.querySelector<HTMLElement>("[data-slot='agent-heading']")!
  const row = () => heading().querySelector<HTMLElement>(':scope > .portal-agent-chat')!
  const ownerKey = botWorkspaceOwnerKey({ name: 'default', connectionId: 'studio', sourceScoped: true } as never)

  expect(row().getAttribute('aria-current')).toBeNull()

  act(() => {
    $sessionTiles.set([
      {
        storedSessionId: 'bot-chat',
        workspaceMode: 'bots',
        workspaceOwnerKey: ownerKey,
        workspaceTabTitle: 'Bot Chat'
      } as never
    ])
    $selectedStoredSessionId.set('bot-chat')
  })

  expect(heading().hasAttribute('data-active-agent')).toBe(true)
  expect(row().getAttribute('aria-current')).toBe('page')

  // A regular child chat of the same agent is not its Bot Chat: the heading stays active for the
  // parent agent while the Bot Chat row clears aria-current="page".
  act(() => {
    $sessionTiles.set([{ storedSessionId: 'child-chat', workspaceMode: 'chat' } as never])
    $selectedStoredSessionId.set('child-chat')
  })

  expect(heading().hasAttribute('data-active-agent')).toBe(true)
  expect(row().getAttribute('aria-current')).toBeNull()
})

it('HADESK-439: merges null and local into one device heading and keeps DOM nodes mounted across null -> local', () => {
  // The hand-built rows below are the whole fleet: no saved machine may add a heading of its own.
  $fleetRoster.set(null)
  const localRow = (connectionId: null | string, profile: string, label: string): SimplifiedAgent => ({
    connectionId,
    gateway: 'This device',
    id: JSON.stringify([connectionId, profile]),
    label,
    profile
  })
  const nullDefault = localRow(null, 'default', 'Hermes')
  const localDefault = localRow('local', 'default', 'Hermes')
  const localOps = localRow('local', 'ops', 'Ops')

  const onToggle = vi.fn()
  const view = mount([nullDefault], {}, onToggle, '', new Map(), null)
  const initialGroup = view.container.querySelector('[data-slot="gateway-group"]')
  const initialCard = view.container.querySelector('[data-slot="agent-group"]')
  expect(view.container.querySelectorAll('[data-slot="gateway-heading"]')).toHaveLength(1)

  fireEvent.click(screen.getAllByRole('button', { name: en.shell.gatewayMenu.collapseAgentsFor('This device') })[0]!)
  expect(onToggle).toHaveBeenCalledWith(JSON.stringify(['gateway', 'local']), true)

  const transitions: Array<{
    agents: SimplifiedAgent[]
    checkInitialCard?: boolean
    expanded?: Record<string, boolean>
    expectedAgents: number
    expectedOpen: string
    owner: null | string
  }> = [
    { agents: [localDefault], checkInitialCard: true, expectedAgents: 1, expectedOpen: 'true', owner: 'local' },
    {
      agents: [localDefault],
      expanded: { [JSON.stringify(['gateway', null])]: false },
      expectedAgents: 1,
      expectedOpen: 'false',
      owner: 'local'
    },
    // Canonical ["gateway","local"]: true wins over a stale legacy ["gateway",null]: false even if owner returns to null.
    {
      agents: [nullDefault],
      expanded: { [JSON.stringify(['gateway', 'local'])]: true, [JSON.stringify(['gateway', null])]: false },
      expectedAgents: 1,
      expectedOpen: 'true',
      owner: null
    },
    { agents: [nullDefault, localOps], expectedAgents: 2, expectedOpen: 'true', owner: 'local' }
  ]

  for (const step of transitions) {
    view.rerender(groupsTree(step.agents, step.expanded ?? {}, () => {}, '', new Map(), step.owner))
    expect(view.container.querySelectorAll('[data-slot="gateway-heading"]')).toHaveLength(1)
    expect(view.container.querySelector('[data-slot="gateway-group"]')).toBe(initialGroup)
    expect(view.container.querySelector('[data-slot="gateway-group"]')?.getAttribute('data-open')).toBe(
      step.expectedOpen
    )
    if (step.expectedOpen === 'true') {
      expect(view.container.querySelectorAll('[data-slot="agent-group"]')).toHaveLength(step.expectedAgents)
    }
    if (step.checkInitialCard) {
      expect(view.container.querySelector('[data-slot="agent-group"]')).toBe(initialCard)
    }
  }
})

it('leaves a tool-only SSH machine out of the sidebar', () => {
  $connectionsRegistry.set({
    connections: [
      { id: 'hass', kind: 'ssh', label: 'Hass', host: 'hass.lan', agentExec: true, agentToolsOnly: true },
      { id: 'studio', kind: 'local', label: 'Studio' }
    ],
    primary: 'studio',
    secureTokenStorage: true,
    version: 2
  } as never)

  mount([agent('studio', 'default', 'Studio')])

  expect(screen.queryByRole('group', { name: 'Hass' })).toBeNull()
  expect(screen.getByRole('group', { name: 'Studio' })).toBeTruthy()
})

const framed = (container: HTMLElement) =>
  [...container.querySelectorAll('[data-slot="agent-group"]')]
    .filter(card => card.querySelector('[data-outline-visible], [data-active-agent]'))
    .map(card => card.getAttribute('aria-label'))

it('frames only the card of the chat on screen, not every open one, also after the app starts again', () => {
  const team = ['atlas', 'juno', 'vega'].map(name => agent('studio', name, 'Studio'))
  const open = (profile: string) =>
    act(() => {
      $sessionTiles.set([{ ownerRoute: { connectionId: 'studio', profile }, storedSessionId: `${profile}-chat` } as never])
      $selectedStoredSessionId.set(`${profile}-chat`)
    })

  open('juno')
  const view = mount(team)
  expect(framed(view.container)).toEqual(['juno · Studio'])

  view.unmount()
  expect(framed(mount(team).container)).toEqual(['juno · Studio'])
})

it('lights no card while a group chat is in front, and the card again on the way back', () => {
  const room = 'plugin-workspace:hermes-bots:group:launch'
  const tree = $layoutTree.get()
  const front = (active: string) => act(() => $layoutTree.set(group(['workspace', room], { active, id: 'main' })))

  $sessionTiles.set([{ ownerRoute: { connectionId: 'studio', profile: 'juno' }, storedSessionId: 'juno-chat' } as never])
  $selectedStoredSessionId.set('juno-chat')
  $activeTreeGroup.set('main')
  front('workspace')
  const view = mount([agent('studio', 'atlas', 'Studio'), agent('studio', 'juno', 'Studio')])
  const lit = () => view.container.querySelectorAll('[data-active-agent]').length

  expect(lit()).toBe(1)
  front(room)
  expect(lit()).toBe(0)
  front('workspace')
  expect(lit()).toBe(1)

  view.unmount()
  $activeTreeGroup.set(null)
  $layoutTree.set(tree)
})

it('leaves the scrolled list alone on the way back from a group chat, and still brings another agent into view', () => {
  const room = 'plugin-workspace:hermes-bots:group:launch'
  const tree = $layoutTree.get()
  const front = (active: string) => act(() => $layoutTree.set(group(['workspace', room], { active, id: 'main' })))
  const open = (profile: string) =>
    act(() => {
      $sessionTiles.set([{ ownerRoute: { connectionId: 'studio', profile }, storedSessionId: `${profile}-chat` } as never])
      $selectedStoredSessionId.set(`${profile}-chat`)
    })

  open('juno')
  $activeTreeGroup.set('main')
  front('workspace')
  const view = mount([agent('studio', 'atlas', 'Studio'), agent('studio', 'juno', 'Studio')])
  // Every card lies below the 300px the list shows.
  const box = (top: number, height: number) => ({ bottom: top + height, height, top }) as DOMRect
  const boxes = vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(() => box(600, 40))
  view.container.style.overflowY = 'auto'
  view.container.getBoundingClientRect = () => box(0, 300)

  front(room)
  front('workspace')
  expect(framed(view.container)).toEqual(['juno · Studio'])
  expect(view.container.scrollTop).toBe(0)
  open('atlas')
  expect(view.container.scrollTop).toBeGreaterThan(0)

  boxes.mockRestore()
  view.unmount()
  $activeTreeGroup.set(null)
  $layoutTree.set(tree)
})

it('frames no card once the window holds no chat', () => {
  $sessionTiles.set([{ ownerRoute: { connectionId: 'studio', profile: 'juno' }, storedSessionId: 'juno-chat' } as never])
  $selectedStoredSessionId.set('juno-chat')
  const view = mount([agent('studio', 'default', 'Studio'), agent('studio', 'juno', 'Studio')])
  expect(framed(view.container)).toEqual(['juno · Studio'])

  act(() => {
    $sessionTiles.set([])
    $selectedStoredSessionId.set(null)
  })
  expect(framed(view.container)).toEqual([])
})

describe('the card of an unsent chat', () => {
  const team = [
    agent('studio', 'default', 'Studio'),
    agent('studio', 'juno', 'Studio'),
    agent('lab', 'default', 'Lab box')
  ]
  const newChat = (route: null | { connectionId: string; profile: string } = null) =>
    act(() => {
      profile.$newChatRoute.set(route as never)
      $freshDraftReady.set(true)
    })

  afterEach(() => {
    profile.$newChatRoute.set(null)
    $freshDraftReady.set(false)
    $workspaceIsPage.set(false)
    $sessionTiles.set([])
  })

  it('is the one its first message goes to, and follows another pick, through the send', () => {
    const view = mount(team)
    newChat()
    expect(framed(view.container)).toEqual(['default · Studio'])
    newChat({ connectionId: 'studio', profile: 'juno' })
    expect(framed(view.container)).toEqual(['juno · Studio'])
    newChat({ connectionId: 'lab', profile: 'default' })
    expect(framed(view.container)).toEqual(['default · Lab box'])

    // The first message creates the session: its runtime is there a moment before its stored id.
    recordRuntimeSessionEventScope({ connectionId: 'lab', profile: 'default', session_id: 'rt-new' })
    act(() => {
      $freshDraftReady.set(false)
      $activeSessionId.set('rt-new')
    })
    expect(framed(view.container)).toEqual(['default · Lab box'])
  })

  it('is the focused one of two drafts in a split', () => {
    const tree = $layoutTree.get()
    const tab = 'session-tile:draft-lab'
    $sessionTiles.set([
      { ownerRoute: { connectionId: 'lab', profile: 'default' }, storedSessionId: 'draft-lab' } as never
    ])
    $layoutTree.set(split('row', [group(['workspace'], { id: 'left' }), group([tab], { id: 'right' })]))
    const view = mount(team)
    newChat({ connectionId: 'studio', profile: 'juno' })

    act(() => $activeTreeGroup.set('right'))
    expect(framed(view.container)).toEqual(['default · Lab box'])
    act(() => $activeTreeGroup.set('left'))
    expect(framed(view.container)).toEqual(['juno · Studio'])

    view.unmount()
    $activeTreeGroup.set(null)
    $layoutTree.set(tree)
  })

  it('is not framed behind a page or a group chat, nor once its own row is gone', () => {
    const room = 'plugin-workspace:hermes-bots:group:launch'
    const tree = $layoutTree.get()
    const front = (active: string) => act(() => $layoutTree.set(group(['workspace', room], { active, id: 'main' })))
    $activeTreeGroup.set('main')
    front('workspace')
    const view = mount(team)
    newChat()
    expect(framed(view.container)).toEqual(['default · Studio'])

    act(() => $workspaceIsPage.set(true))
    expect(framed(view.container)).toEqual([])
    act(() => $workspaceIsPage.set(false))
    front(room)
    expect(framed(view.container)).toEqual([])
    front('workspace')
    expect(framed(view.container)).toEqual(['default · Studio'])
    act(() => $dismissedMainDraftKey.set($freshDraftKey.get()))
    expect(framed(view.container)).toEqual([])

    view.unmount()
    $dismissedMainDraftKey.set(null)
    $activeTreeGroup.set(null)
    $layoutTree.set(tree)
  })
})

it('lights one of two rows that stand for the same backend agent: the one the chat was opened under', () => {
  const alias: SimplifiedAgent = { ...agent('studio', 'research', 'Studio'), targetProfile: 'default' }
  const view = mount([agent('studio', 'default', 'Studio'), alias])
  const open = (profile: string) =>
    act(() => {
      $sessionTiles.set([
        { ownerRoute: { connectionId: 'studio', profile, targetProfile: 'default' }, storedSessionId: 'chat' } as never
      ])
      $selectedStoredSessionId.set('chat')
    })
  const lit = () =>
    [...view.container.querySelectorAll('[data-slot="agent-group"][aria-current]')].map(card => card.getAttribute('aria-label'))

  open('research')
  expect(lit()).toEqual(['research · Studio'])
  open('default')
  expect(lit()).toEqual(['default · Studio'])
})

it('says on the card what the agent\'s hidden Bot Chat is doing: working, needs you, then unread', () => {
  $pluginRecords.set({ 'hermes-bots': { id: 'hermes-bots', kind: 'bundled', name: 'Bot Mode', status: 'loaded' } })
  const roster = (remoteTurn?: 'needs-input' | 'working') =>
    act(() =>
      $lastRoster.set([
        {
          canonical_session: { id: 'bot-juno' },
          connectionId: 'studio',
          name: 'juno',
          remoteSource: true,
          remoteTurn,
          sourceReachable: true,
          sourceScoped: true
        }
      ] as never)
    )
  const view = mount([agent('studio', 'atlas', 'Studio'), agent('studio', 'juno', 'Studio')])
  const mark = (name: string) =>
    within(screen.getByRole('group', { name: `${name} · Studio` })).queryByText(
      (_text, node) => node?.getAttribute('data-slot') === 'collapsed-live-rollup'
    )?.dataset.state

  for (const turn of ['working', 'needs-input'] as const) {
    roster(turn)
    expect(mark('juno')).toBe(turn)
    expect(mark('atlas')).toBeUndefined()
  }

  roster()
  expect(mark('juno')).toBeUndefined()
  // A mark alone (a turn stopped before any output, a prompt waiting since before a reload) is no reply.
  act(() => markSessionUnreadFinished('bot-juno', 'juno', 'studio'))
  expect(mark('juno')).toBeUndefined()
  act(() => $unseenBotReplies.set({ [ownerUnreadId('bot-juno', 'juno', 'studio')]: true }))
  expect(mark('juno')).toBe('unread')
  expect(view.getByRole('button', { name: 'juno, Unread' })).toBeTruthy()
  act(() => ackStoredSessionId('bot-juno', 'juno', 'studio'))
  expect(mark('juno')).toBeUndefined()
  $pluginRecords.set({})
})

it('HADESK-439: gives distinct React keys to sibling rows sharing a targetProfile', () => {
  const errorSpy = vi.spyOn(console, 'error').mockImplementation(() => {})
  try {
    const primary = agent('studio', 'default', 'Studio')
    const alias: SimplifiedAgent = { ...agent('studio', 'research', 'Studio'), targetProfile: 'default' }
    const view = mount([primary, alias])

    expect(view.container.querySelectorAll('[data-slot="agent-group"]')).toHaveLength(2)
    expect(
      errorSpy.mock.calls.some(args => args.some(arg => typeof arg === 'string' && arg.includes('same key')))
    ).toBe(false)
  } finally {
    errorSpy.mockRestore()
  }
})

it('redraws only the heading of the agent whose chats changed when the list is rebuilt', () => {
  const names = ['atlas', 'juno', 'orion', 'vega']
  // The sidebar rebuilds every agent and chat list whenever any chat starts, as a new chat does.
  const rebuilt = () => names.map(name => agent('studio', name, 'Studio'))
  const chat = (id: string) => ({ id, profile: 'x' }) as SessionInfo
  const kept = new Map(names.map(name => [name, chat(name)]))
  const chats = (extra?: string) =>
    new Map(
      rebuilt().map(one => [
        agentKey(one),
        [kept.get(one.profile)!, ...(one.profile === extra ? [chat(`${extra}-new`)] : [])]
      ])
    )
  const view = mount(rebuilt(), {}, () => {}, '', chats())

  drawnHeadings.length = 0
  view.rerender(groupsTree(rebuilt(), {}, () => {}, '', chats('juno')))

  expect([...new Set(drawnHeadings)]).toEqual(['juno'])
})
