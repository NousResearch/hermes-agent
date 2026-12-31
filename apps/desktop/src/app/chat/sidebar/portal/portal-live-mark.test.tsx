import { act, cleanup, render, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $fleetRoster } from '@/store/fleet-roster'
import { setInterfaceMode } from '@/store/interface-mode'
import { $liveWorkRoster, setLiveWorkRosterSource } from '@/store/live-work-roster'
import { $portalAgentProjects, $portalProjectExpanded } from '@/store/portal-projects'
import { clearAllPrompts, setApprovalRequest } from '@/store/prompts'
import { $connection, $gatewayState, $sessions, $unreadFinishedSessionIds } from '@/store/session'
import { clearAllSessionStates, publishSessionState } from '@/store/session-states'
import { $subagentsBySession } from '@/store/subagents'
import { stubMenuDomApis } from '@/test/jsdom'
import { makeCwdSession } from '@/test/session-info'

import type * as BotChatRow from '../simplified-bot-chat-row'
import { agentKey, type SimplifiedAgent } from '../use-simplified-agents'

import { useNewAgentOffers } from './new-agent-offers'
import { PortalAgentGroups } from './portal-agent-groups'
import { PortalAgentProjects } from './portal-agent-projects'
import { PortalChatTabMark } from './portal-live-mark'
import { PortalSidebarLiveRegion } from './portal-sidebar-live-region'
import { clearTypeTransitions } from './portal-type-label'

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
  clearTypeTransitions()
  setInterfaceMode('simple')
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
  $subagentsBySession.set({})
  $unreadFinishedSessionIds.set([])
})

afterEach(() => {
  cleanup()
  clearAllSessionStates()
  clearTypeTransitions()
  setInterfaceMode('simple')
  $portalAgentProjects.set({})
  $portalProjectExpanded.set({})
  $sessions.set([])
  $subagentsBySession.set({})
  $unreadFinishedSessionIds.set([])
  $fleetRoster.set(null)
  $connection.set(null)
  $gatewayState.set('idle')
  $apiRequestScope.set({ connectionId: null, profile: null })
})

describe('collapsed sidebar containers roll up live work (HADESK-284)', () => {
  it('shows a dominant glyph + count roll-up on a collapsed project row and hides it when expanded', () => {
    const running = makeCwdSession('/repo', {
      connection_id: 'studio',
      id: 'proj-running',
      profile: 'default',
      title: 'Running project chat'
    })

    const waiting = makeCwdSession('/repo', {
      connection_id: 'studio',
      id: 'proj-waiting',
      profile: 'default',
      title: 'Waiting project chat'
    })

    $sessions.set([running, waiting])
    publishSessionState('rt-proj-running', { ...createClientSessionState('proj-running'), busy: true })
    publishSessionState('rt-proj-waiting', {
      ...createClientSessionState('proj-waiting'),
      busy: true,
      needsInput: true
    })

    const project = {
      createdAt: 1,
      id: 'proj-1',
      name: 'Frontend QA'
    }

    $portalAgentProjects.set({
      [agentKey(STUDIO_AGENT)]: {
        projects: [project],
        sessionProject: { 'proj-running': 'proj-1', 'proj-waiting': 'proj-1' }
      }
    })

    const mountProjects = () =>
      render(
        <MemoryRouter>
          <StableNavigateProvider>
            <RootTooltipProvider>
              <PortalAgentProjects
                agent={STUDIO_AGENT}
                allAgentSessionIds={['proj-running', 'proj-waiting']}
                gatewayOpen
                owner={{ connectionId: 'studio', profile: 'default' }}
                projects={[project]}
                renderChats={() => null}
                searching={false}
                sessionsByProject={new Map([['proj-1', [running, waiting]]])}
              />
            </RootTooltipProvider>
          </StableNavigateProvider>
        </MemoryRouter>
      )

    $portalProjectExpanded.set({ 'proj-1': false })
    const collapsed = mountProjects()
    const collapsedBtn = collapsed.container.querySelector<HTMLElement>('[data-slot="portal-project-row"]')!

    expect(collapsedBtn.dataset.working).toBe('true')
    const rollup = collapsedBtn.querySelector<HTMLElement>('[data-slot="collapsed-live-rollup"]')!
    expect(rollup).not.toBeNull()
    expect(rollup.dataset.state).toBe('needs-input')
    expect(rollup.textContent).toBe('1 needs you · 1 working')
    expect(collapsedBtn.getAttribute('aria-label')).toBe('Frontend QA, 1 needs you, 1 working')
    collapsed.unmount()

    $portalProjectExpanded.set({ 'proj-1': true })
    const expanded = mountProjects()
    const expandedBtn = expanded.container.querySelector<HTMLElement>('[data-slot="portal-project-row"]')!

    expect(expandedBtn.dataset.working).toBeUndefined()
    expect(expandedBtn.querySelector('[data-slot="collapsed-live-rollup"]')).toBeNull()
    expect(expandedBtn.getAttribute('aria-label')).toBeNull()
  })

  it('replaces the subtitle line on a collapsed agent card with the roll-up and updates its accessible name', () => {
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
    publishSessionState('rt-agent-waiting', {
      ...createClientSessionState('agent-waiting'),
      busy: true,
      needsInput: true
    })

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

    const collapsed = mountGroups(false, [running, waiting])
    const heading = collapsed.container.querySelector<HTMLElement>('[data-slot="agent-heading"]')!

    expect(heading.dataset.working).toBe('true')
    const rollup = heading.querySelector<HTMLElement>('[data-slot="collapsed-live-rollup"]')!
    expect(rollup).not.toBeNull()
    expect(rollup.dataset.state).toBe('needs-input')
    expect(rollup.textContent).toBe('1 needs you · 1 working')
    expect(within(heading).getByRole('button', { name: 'Hermes, 1 needs you, 1 working' })).toBeTruthy()
    collapsed.unmount()

    const expanded = mountGroups(true, [running, waiting])
    const expandedHeading = expanded.container.querySelector<HTMLElement>('[data-slot="agent-heading"]')!

    expect(expandedHeading.dataset.working).toBeUndefined()
    expect(expandedHeading.querySelector('[data-slot="collapsed-live-rollup"]')).toBeNull()
  })
})

describe('PortalSidebarLiveRegion (HADESK-284 § 6)', () => {
  it('announces only reply-ready, all-tasks-done, and needs-input transitions', () => {
    const chat = makeCwdSession('/repo', {
      connection_id: 'studio',
      id: 'live-1',
      profile: 'default',
      title: 'Refactor auth middleware'
    })

    $sessions.set([chat])
    publishSessionState('rt-live-1', { ...createClientSessionState('live-1'), busy: true })

    const { container } = render(<PortalSidebarLiveRegion sessions={[chat]} />)
    const region = container.querySelector<HTMLElement>('[data-slot="sidebar-live-region"]')!

    expect(region.textContent).toBe('')

    act(() => {
      $subagentsBySession.set({
        'rt-live-1': [
          {
            filesRead: [],
            filesWritten: [],
            goal: 'Audit 1',
            id: 'a1',
            parentId: null,
            startedAt: 1,
            status: 'running',
            stream: [],
            taskCount: 2,
            taskIndex: 0,
            updatedAt: 2
          },
          {
            filesRead: [],
            filesWritten: [],
            goal: 'Audit 2',
            id: 'a2',
            parentId: null,
            startedAt: 2,
            status: 'running',
            stream: [],
            taskCount: 2,
            taskIndex: 1,
            updatedAt: 3
          }
        ]
      })
      publishSessionState('rt-live-1', { ...createClientSessionState('live-1'), busy: false })
    })
    expect(region.textContent).toBe('Refactor auth middleware: reply ready, 2 tasks still running')

    // Count decrement while still delegating must NOT re-announce.
    act(() => {
      $subagentsBySession.set({
        'rt-live-1': [
          {
            filesRead: [],
            filesWritten: [],
            goal: 'Audit 1',
            id: 'a1',
            parentId: null,
            startedAt: 1,
            status: 'completed',
            stream: [],
            taskCount: 2,
            taskIndex: 0,
            updatedAt: 4
          },
          {
            filesRead: [],
            filesWritten: [],
            goal: 'Audit 2',
            id: 'a2',
            parentId: null,
            startedAt: 2,
            status: 'running',
            stream: [],
            taskCount: 2,
            taskIndex: 1,
            updatedAt: 5
          }
        ]
      })
    })
    expect(region.textContent).toBe('Refactor auth middleware: reply ready, 2 tasks still running')

    // delegating -> idle announces all tasks done.
    act(() => {
      $subagentsBySession.set({})
    })
    expect(region.textContent).toBe('Refactor auth middleware: all tasks done')

    // Entering needs-input announces needs input.
    act(() => {
      publishSessionState('rt-live-1', { ...createClientSessionState('live-1'), busy: true, needsInput: true })
    })
    expect(region.textContent).toBe('Refactor auth middleware: Needs your input')
  })

  it('announces a chat that asks for input again with the same words', () => {
    const chat = makeCwdSession('/repo', {
      connection_id: 'studio',
      id: 'live-2',
      profile: 'default',
      title: 'Deploy preview'
    })

    $sessions.set([chat])
    publishSessionState('rt-live-2', { ...createClientSessionState('live-2'), busy: true })

    const { container } = render(<PortalSidebarLiveRegion sessions={[chat]} />)
    const region = container.querySelector<HTMLElement>('[data-slot="sidebar-live-region"]')!

    const ask = () =>
      act(() =>
        publishSessionState('rt-live-2', { ...createClientSessionState('live-2'), busy: true, needsInput: true })
      )

    ask()
    const firstAnnouncement = region.firstChild
    expect(region.textContent).toBe('Deploy preview: Needs your input')

    // Answered, then asked again: nothing announced in between, so the words repeat exactly.
    act(() => publishSessionState('rt-live-2', { ...createClientSessionState('live-2'), busy: true }))
    ask()

    expect(region.textContent).toBe('Deploy preview: Needs your input')
    // A screen reader hears a live region change; an identical string in the same node is none.
    expect(region.firstChild).not.toBe(firstAnnouncement)
  })

  it('leaves an approval to the chat on screen that speaks it, and still announces any other need for input', () => {
    const chat = makeCwdSession('/repo', { id: 'live-9', profile: 'default', title: 'Cleanup' })
    // Compressed since it was opened: the open chat may still go by its first id.
    chat._lineage_root_id = 'first-9'

    $sessions.set([chat])
    publishSessionState('rt-live-9', { ...createClientSessionState('live-9'), busy: true })

    // The chat is open: its approval stack (and that stack's own live region) is on screen.
    const { container } = render(
      <>
        <section data-approval-stack="" data-session-id="rt-live-9" data-stored-session-id="first-9" />
        <PortalSidebarLiveRegion sessions={[chat]} />
      </>
    )

    const region = container.querySelector<HTMLElement>('[data-slot="sidebar-live-region"]')!
    const stack = container.querySelector<HTMLElement>('[data-approval-stack]')!

    const ask = (approval: boolean) =>
      act(() => {
        if (approval) {
          setApprovalRequest({ command: 'rm -rf build', description: '', requestId: 'a1', sessionId: 'rt-live-9' })
        }

        publishSessionState('rt-live-9', { ...createClientSessionState('live-9'), busy: true, needsInput: true })
      })

    const answer = () =>
      act(() => {
        clearAllPrompts()
        publishSessionState('rt-live-9', { ...createClientSessionState('live-9'), busy: true })
      })

    // An approval card in the open chat is announced by the card's own region, so the sidebar stays quiet.
    ask(true)
    expect(region.textContent).toBe('')
    answer()

    // A question that is not an approval card has no other voice: the sidebar speaks it.
    ask(false)
    expect(region.textContent).toBe('Cleanup: Needs your input')
    answer()

    // The same chat kept in an inactive tab speaks nothing itself, so the sidebar announces its approval.
    stack.setAttribute('data-pane-hidden', '')
    ask(true)
    expect(region.textContent).toBe('Cleanup: Needs your input')
  })

  it('announces every chat that changed together, the ones that need input first', () => {
    const chats = [
      makeCwdSession('/repo', { connection_id: 'studio', id: 'live-a', profile: 'default', title: 'Audit A' }),
      makeCwdSession('/repo', { connection_id: 'studio', id: 'live-b', profile: 'default', title: 'Audit B' }),
      makeCwdSession('/repo', { connection_id: 'studio', id: 'live-c', profile: 'default', title: 'Deploy C' })
    ]

    const runningTask = (id: string) => ({
      filesRead: [],
      filesWritten: [],
      goal: `Audit ${id}`,
      id,
      parentId: null,
      startedAt: 1,
      status: 'running' as const,
      stream: [],
      taskCount: 1,
      taskIndex: 0,
      updatedAt: 2
    })

    $sessions.set(chats)
    publishSessionState('rt-live-a', { ...createClientSessionState('live-a'), busy: false })
    publishSessionState('rt-live-b', { ...createClientSessionState('live-b'), busy: false })
    publishSessionState('rt-live-c', { ...createClientSessionState('live-c'), busy: true })
    $subagentsBySession.set({ 'rt-live-a': [runningTask('a')], 'rt-live-b': [runningTask('b')] })

    const { container } = render(<PortalSidebarLiveRegion sessions={chats} />)
    const region = container.querySelector<HTMLElement>('[data-slot="sidebar-live-region"]')!
    const announced = () => [...region.querySelectorAll('p')].map(line => line.textContent)

    act(() => {
      // Three changes before the sidebar renders again: A's delegation ends, C asks for input, and
      // B's delegation ends last.
      $subagentsBySession.set({ 'rt-live-b': [runningTask('b')] })
      publishSessionState('rt-live-c', { ...createClientSessionState('live-c'), busy: true, needsInput: true })
      $subagentsBySession.set({})
    })

    expect(region.textContent).toContain('Deploy C: Needs your input')
    expect(announced()).toEqual(['Deploy C: Needs your input', 'Audit A: all tasks done', 'Audit B: all tasks done'])
  })
})

describe('chat tab live mark', () => {
  const chat = (id: string, title: string) =>
    makeCwdSession('/repo', { connection_id: 'studio', id, profile: 'default', title })

  const markFor = (id: string) => {
    const { container } = render(<PortalChatTabMark storedSessionId={id} />)

    return container.querySelector<HTMLElement>('.portal-row-mark')
  }

  it('shows a waiting loop on a quiet tab, keeps its unread dot, and yields to a running turn', () => {
    $sessions.set([chat('tab-loop', 'Looping chat')])
    setLiveWorkRosterSource('studio', [{ loop: true, session_id: 'tab-loop' }], 1, ['tab-loop'])

    const { container } = render(<PortalChatTabMark storedSessionId="tab-loop" />)
    const glyph = () => container.querySelector<HTMLElement>('[data-glyph]')

    expect(glyph()?.dataset.glyph).toBe('loop')
    expect(glyph()?.querySelector('circle')).toBeNull()

    act(() => $unreadFinishedSessionIds.set(['tab-loop']))
    expect(glyph()?.dataset.glyph).toBe('loop')
    expect(glyph()?.querySelector('circle')).not.toBeNull()

    act(() => publishSessionState('rt-tab-loop', { ...createClientSessionState('tab-loop'), busy: true }))
    expect(glyph()?.dataset.glyph).toBe('spinner')

    act(() => $liveWorkRoster.set({}))
  })

  it('keeps an idle tab unmarked so the strip stays quiet', () => {
    $sessions.set([chat('tab-idle', 'Idle chat')])

    expect(markFor('tab-idle')).toBeNull()
  })

  it('leads a working tab with the sidebar row’s running glyph', () => {
    $sessions.set([chat('tab-working', 'Working chat')])
    publishSessionState('rt-tab-working', { ...createClientSessionState('tab-working'), busy: true })

    expect(markFor('tab-working')?.dataset.state).toBe('working')
  })

  it('leads a tab waiting on the user with the attention glyph', () => {
    $sessions.set([chat('tab-waiting', 'Waiting chat')])
    publishSessionState('rt-tab-waiting', {
      ...createClientSessionState('tab-waiting'),
      busy: true,
      needsInput: true
    })

    expect(markFor('tab-waiting')?.dataset.state).toBe('needs-input')
  })

  it('leads a tab whose turn finished unread with the unread dot', () => {
    $sessions.set([chat('tab-unread', 'Unread chat')])
    $unreadFinishedSessionIds.set(['tab-unread'])

    const mark = markFor('tab-unread')

    expect(mark?.dataset.state).toBe('unread')
    expect(mark?.querySelector('.portal-indicator-dot--unread')).not.toBeNull()
  })
})
