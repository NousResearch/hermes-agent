import { act, cleanup, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { en } from '@/i18n/en'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $fleetRoster } from '@/store/fleet-roster'
import { $portalAgentProjects, $portalProjectExpanded } from '@/store/portal-projects'
import { $connection, $gatewayState, $sessions } from '@/store/session'
import { clearAllSessionStates, publishSessionState, setSessionStalled } from '@/store/session-states'
import { $subagentsBySession } from '@/store/subagents'
import { stubMenuDomApis } from '@/test/jsdom'
import { makeCwdSession } from '@/test/session-info'

import type * as BotChatRow from '../simplified-bot-chat-row'
import { SimplifiedSessionList } from '../simplified-session-list'
import { agentKey, type SimplifiedAgent } from '../use-simplified-agents'

import { useNewAgentOffers } from './new-agent-offers'
import { PortalAgentGroups } from './portal-agent-groups'
import { PortalAgentProjects } from './portal-agent-projects'

vi.mock('../simplified-bot-chat-row', async original => ({
  ...(await original<typeof BotChatRow>()),
  useBotModeLoaded: () => false
}))

const STUDIO_AGENT: SimplifiedAgent = {
  connectionId: 'studio',
  gateway: 'Studio',
  id: JSON.stringify(['studio', 'default']),
  label: 'Hermes',
  profile: 'default'
}

const noop = () => {}

function Groups(props: Omit<Parameters<typeof PortalAgentGroups>[0], 'newAgent'>) {
  return <PortalAgentGroups {...props} newAgent={useNewAgentOffers(props.agents)} />
}

beforeEach(() => {
  stubMenuDomApis()
  clearAllSessionStates()
  $apiRequestScope.set({ connectionId: 'studio', profile: 'default' })
  $gatewayState.set('open')
  $connection.set({ connectionId: 'studio' } as never)
  $fleetRoster.set({
    agents: [{ connectionId: 'studio', profile: 'default' }],
    sources: [{ connectionId: 'studio', reachable: true }]
  } as never)
  $portalAgentProjects.set({})
  $portalProjectExpanded.set({})
  $sessions.set([])
})

afterEach(() => {
  cleanup()
  clearAllSessionStates()
  $portalAgentProjects.set({})
  $portalProjectExpanded.set({})
  $sessions.set([])
  $subagentsBySession.set({})
  $fleetRoster.set(null)
  $connection.set(null)
  $gatewayState.set('idle')
  $apiRequestScope.set({ connectionId: null, profile: null })
})

describe('collapsed sidebar containers surface live work', () => {
  it('shows the running arc and spinner on a collapsed project row, and hides them when expanded', () => {
    const running = makeCwdSession('/repo', {
      connection_id: 'studio',
      id: 'proj-running',
      profile: 'default',
      title: 'Running project chat'
    })

    $sessions.set([running])
    publishSessionState('rt-proj-running', { ...createClientSessionState('proj-running'), busy: true })

    const project = {
      createdAt: 1,
      id: 'proj-1',
      name: 'Frontend QA'
    }

    $portalAgentProjects.set({
      [agentKey(STUDIO_AGENT)]: {
        projects: [project],
        sessionProject: { 'proj-running': 'proj-1' }
      }
    })

    const mountProjects = () =>
      render(
        <MemoryRouter>
          <StableNavigateProvider>
            <RootTooltipProvider>
              <PortalAgentProjects
                agent={STUDIO_AGENT}
                allAgentSessionIds={['proj-running']}
                gatewayOpen
                owner={{ connectionId: 'studio', profile: 'default' }}
                projects={[project]}
                renderChats={() => null}
                searching={false}
                sessionsByProject={new Map([['proj-1', [running]]])}
              />
            </RootTooltipProvider>
          </StableNavigateProvider>
        </MemoryRouter>
      )

    // Collapsed project row surfaces the running indicator.
    $portalProjectExpanded.set({ 'proj-1': false })
    const collapsed = mountProjects()
    const collapsedBtn = collapsed.container.querySelector<HTMLElement>('[data-slot="portal-project-row"]')!

    expect(collapsedBtn.dataset.working).toBe('true')
    expect(collapsedBtn.querySelector('.arc-border.arc-row')).not.toBeNull()
    expect(
      collapsedBtn.querySelector(
        `[data-slot="collapsed-live-status"][data-state="working"] .portal-row-spinner[aria-label="${en.sidebar.row.sessionRunning}"]`
      )
    ).not.toBeNull()

    collapsed.unmount()

    // Expanded project row leaves the indicator on the visible child chat row instead.
    $portalProjectExpanded.set({ 'proj-1': true })
    const expanded = mountProjects()
    const expandedBtn = expanded.container.querySelector<HTMLElement>('[data-slot="portal-project-row"]')!

    expect(expandedBtn.dataset.working).toBeUndefined()
    expect(expandedBtn.querySelector('.arc-border.arc-row')).toBeNull()
    expect(expandedBtn.querySelector('[data-slot="collapsed-live-status"]')).toBeNull()
  })

  it('shows the running arc and spinner on a collapsed agent card, and yields to needs-input without an arc', () => {
    const running = makeCwdSession('/repo', {
      connection_id: 'studio',
      id: 'agent-running',
      profile: 'default',
      title: 'Running agent chat'
    })

    const waiting = makeCwdSession('/repo', {
      connection_id: 'studio',
      id: 'agent-waiting',
      profile: 'default',
      title: 'Waiting agent chat'
    })

    $sessions.set([running, waiting])
    publishSessionState('rt-agent-running', { ...createClientSessionState('agent-running'), busy: true })

    const mountGroups = (expanded: boolean, sessions: (typeof running)[]) =>
      render(
        <MemoryRouter>
          <StableNavigateProvider>
            <RootTooltipProvider>
              <Groups
                agents={{
                  agents: [STUDIO_AGENT],
                  owner: 'studio',
                  sessionsByAgent: new Map([[agentKey(STUDIO_AGENT), sessions]])
                }}
                allSessions={sessions}
                expanded={{ [agentKey(STUDIO_AGENT)]: expanded }}
                onNewAgent={noop}
                onOpenAgent={noop}
                onResumeSession={noop}
                onToggle={noop}
                pending={null}
                query=""
                renderSessions={() => null}
                scrollRef={{ current: null }}
              />
            </RootTooltipProvider>
          </StableNavigateProvider>
        </MemoryRouter>
      )

    const collapsed = mountGroups(false, [running])
    const heading = collapsed.container.querySelector<HTMLElement>('[data-slot="agent-heading"]')!

    expect(heading.dataset.working).toBe('true')
    expect(heading.querySelector('.arc-border.arc-row')).not.toBeNull()
    expect(
      heading.querySelector('[data-slot="collapsed-live-status"][data-state="working"] .portal-row-spinner')
    ).not.toBeNull()
    collapsed.unmount()

    // When another chat inside the collapsed agent needs input, needs-input outranks working and drops the arc.
    publishSessionState('rt-agent-waiting', {
      ...createClientSessionState('agent-waiting'),
      busy: true,
      needsInput: true
    })

    const waitingCollapsed = mountGroups(false, [running, waiting])
    const waitingHeading = waitingCollapsed.container.querySelector<HTMLElement>('[data-slot="agent-heading"]')!

    expect(waitingHeading.dataset.working).toBe('true')
    expect(waitingHeading.querySelector('.arc-border.arc-row')).toBeNull()
    expect(waitingHeading.querySelector('[data-slot="collapsed-live-status"][data-state="needs-input"]')).not.toBeNull()
    waitingCollapsed.unmount()

    // Expanding the agent clears the collapsed heading indicator.
    const expanded = mountGroups(true, [running])
    const expandedHeading = expanded.container.querySelector<HTMLElement>('[data-slot="agent-heading"]')!

    expect(expandedHeading.dataset.working).toBeUndefined()
    expect(expandedHeading.querySelector('.arc-border.arc-row')).toBeNull()
    expect(expandedHeading.querySelector('[data-slot="collapsed-live-status"]')).toBeNull()
  })
})

describe('a folded header and the chat rows inside it', () => {
  const project = { createdAt: 1, id: 'proj-parity', name: 'Parity' }

  const chat = makeCwdSession('/repo', {
    connection_id: 'studio',
    id: 'parity-chat',
    profile: 'default',
    title: 'Parity chat'
  })

  const busy = (needsInput = false) =>
    publishSessionState('rt-parity-chat', { ...createClientSessionState('parity-chat'), busy: true, needsInput })

  const LIVE_STATES: [string, () => void][] = [
    ['working', () => busy()],
    ['needs-input', () => busy(true)],
    [
      'stalled',
      () => {
        busy()
        setSessionStalled('parity-chat', true)
      }
    ],
    [
      'delegating',
      () => {
        publishSessionState('rt-parity-chat', { ...createClientSessionState('parity-chat'), busy: false })
        $subagentsBySession.set({
          'rt-parity-chat': [
            {
              filesRead: [],
              filesWritten: [],
              goal: 'test',
              id: 'sub-parity',
              parentId: null,
              startedAt: 0,
              status: 'running',
              stream: [],
              taskCount: 1,
              taskIndex: 0,
              updatedAt: 0
            }
          ]
        })
      }
    ]
  ]

  it.each(LIVE_STATES)('show the same %s mark', (state, enter) => {
    $sessions.set([chat])
    $portalAgentProjects.set({
      [agentKey(STUDIO_AGENT)]: { projects: [project], sessionProject: { 'parity-chat': 'proj-parity' } }
    })
    $portalProjectExpanded.set({ 'proj-parity': false })
    act(enter)

    const header = render(
      <MemoryRouter>
        <StableNavigateProvider>
          <RootTooltipProvider>
            <PortalAgentProjects
              agent={STUDIO_AGENT}
              allAgentSessionIds={['parity-chat']}
              gatewayOpen
              owner={{ connectionId: 'studio', profile: 'default' }}
              projects={[project]}
              renderChats={() => null}
              searching={false}
              sessionsByProject={new Map([['proj-parity', [chat]]])}
            />
          </RootTooltipProvider>
        </StableNavigateProvider>
      </MemoryRouter>
    )

    const rows = render(
      <MemoryRouter>
        <StableNavigateProvider>
          <RootTooltipProvider>
            <SimplifiedSessionList
              activeSessionId={null}
              ambiguousIds={new Set()}
              onArchiveSession={noop}
              onBranchSession={noop}
              onDeleteSession={noop}
              onResumeSession={noop}
              onUpdate={noop}
              pinnedIds={new Set()}
              sessions={[chat]}
            />
          </RootTooltipProvider>
        </StableNavigateProvider>
      </MemoryRouter>
    )

    const folded = header.container.querySelector<HTMLElement>(
      `[data-slot="collapsed-live-status"][data-state="${state}"]`
    )
    const row = rows.container.querySelector<HTMLElement>(`[data-slot="session-status"][data-state="${state}"]`)

    expect(folded).not.toBeNull()
    expect(row).not.toBeNull()
    // One mark, one owner: the folded header paints exactly what the chat row inside it paints.
    expect(folded!.innerHTML).toBe(row!.innerHTML)
  })
})
