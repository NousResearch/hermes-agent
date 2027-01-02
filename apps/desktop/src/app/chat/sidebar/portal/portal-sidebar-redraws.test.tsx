// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { StableNavigateProvider } from '@/app/stable-navigate'
import { SidebarProvider } from '@/components/ui/sidebar'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { $pluginRecords } from '@/contrib/plugins-store'
import type { SessionInfo } from '@/hermes'
import type * as KeepIdentical from '@/lib/keep-identical'
import type * as SameProps from '@/lib/same-props'
import { $botMeta, $lastRoster } from '@/plugins/hermes-bots/data'
import { $screenState } from '@/plugins/hermes-bots/screen-state'
import {
  $hiddenSidebarAgents,
  $portalAgentChatOrder,
  $sidebarAgentExpanded,
  agentSidebarKey
} from '@/store/agent-sidebar-preferences'
import { $fleetRoster } from '@/store/fleet-roster'
import { $pinnedSessionIds, $sidebarShowArchived, $sidebarStatusFilter, setSidebarOrdering } from '@/store/layout'
import { machineSignedIn } from '@/store/machine-sign-in'
import { $portalAgentOrderByMachine } from '@/store/portal-agent-order'
import {
  $portalAgentProjects,
  $portalLocalProjectSessions,
  $portalOptimisticSessionProject,
  $portalProjectBackendSupport,
  $portalProjectExpanded,
  $portalProjectSessions,
  createPortalProject
} from '@/store/portal-projects'
import { $portalSidebarStyle } from '@/store/portal-sidebar-style'
import { $activeGatewayProfile } from '@/store/profile'
import {
  $connection,
  $gatewayState,
  $selectedStoredSessionId,
  $sessionProfilesTruncated,
  $sessionProfilesUsage,
  $sessions,
  $unreadFinishedSessionIds
} from '@/store/session'
import { $sessionStates, $sessionTiles } from '@/store/session-states'
import { stubMenuDomApis } from '@/test/jsdom'

import type * as BranchCopy from './portal-branch-copy'
import type * as SidebarMotion from './portal-sidebar-motion'

// What every card's heading and every agent's chat list call once per render: counting that counts renders.
const renders = vi.hoisted(() => ({ cards: 0, lists: 0 }))
/** While set, nothing counts as unchanged: every card draws again for every event. */
const everything = vi.hoisted(() => ({ redraws: false }))

vi.mock('@/lib/same-props', async importOriginal => {
  const actual = await importOriginal<typeof SameProps>()

  return {
    ...actual,
    samePropsBy: (rules: Parameters<typeof actual.samePropsBy>[0]) => {
      const same = actual.samePropsBy(rules)

      return (prev: never, next: never) => !everything.redraws && same(prev, next)
    }
  }
})
vi.mock('@/lib/keep-identical', async importOriginal => {
  const actual = await importOriginal<typeof KeepIdentical>()
  const honest =
    <T,>(useKeeper: () => (next: T) => T) =>
    () => {
      const keep = useKeeper()

      return (next: T) => (everything.redraws ? next : keep(next))
    }

  return {
    ...actual,
    useListKeeper: honest(actual.useListKeeper),
    useMapKeeper: honest(actual.useMapKeeper),
    useObjectKeeper: honest(actual.useObjectKeeper)
  }
})

vi.mock('./portal-sidebar-motion', async importOriginal => {
  const actual = await importOriginal<typeof SidebarMotion>()

  return {
    ...actual,
    useAgentOutline: (...args: Parameters<typeof actual.useAgentOutline>) => {
      renders.cards += 1

      return actual.useAgentOutline(...args)
    }
  }
})
vi.mock('./portal-branch-copy', async importOriginal => {
  const actual = await importOriginal<typeof BranchCopy>()

  return {
    ...actual,
    usePortalBranchCopy: () => {
      renders.lists += 1

      return actual.usePortalBranchCopy()
    }
  }
})
const getSession = vi.hoisted(() => vi.fn())
vi.mock('@/api/sessions', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getSession
}))
vi.mock('@/store/projects', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  refreshProjectTree: vi.fn(async () => undefined),
  scanAndRecordRepos: vi.fn(async () => undefined)
}))
vi.mock('@/plugins/hermes-bots/roster-actions', () => ({ openRosterBot: vi.fn(async () => true) }))
vi.mock('@/plugins/hermes-bots/create-dialog', () => ({ CreateGroupChatDialog: () => null }))
vi.mock('@/plugins/hermes-bots/i18n', async original =>
  (await import('@/test/bots-screen-mocks')).botsI18nMock(original)
)

import { PortalSidebar } from './portal-sidebar'
import { clearTypeTransitions } from './portal-type-label'

const now = 1_800_000_000
const noop = () => undefined
const names = (count: number) => Array.from({ length: count }, (_, i) => `agent-${String(i).padStart(2, '0')}`)
const owner = (profile: string) => ({ connectionId: 'local', profile })
const keyOf = (profile: string) => agentSidebarKey(owner(profile))

const chat = (profile: string, n: number, more: Partial<SessionInfo> = {}) =>
  ({
    connection_id: 'local',
    cwd: '/loose',
    id: `${profile}-chat-${n}`,
    last_active: now - n * 60,
    message_count: 2,
    profile,
    project_id: null,
    source: 'desktop',
    started_at: now - n * 60 - 30,
    title: `${profile} chat ${n}`,
    ...more
  }) as unknown as SessionInfo

const roster = (profiles: string[], more: Record<string, object> = {}) =>
  profiles.map(name => ({ connectionId: 'local', connectionKind: 'local', name, sourceScoped: true, ...more[name] }))

function seed(profiles: string[]) {
  $gatewayState.set('open')
  $connection.set({ connectionId: 'local' } as never)
  $activeGatewayProfile.set(profiles[0])
  $pluginRecords.set({ 'hermes-bots': { id: 'hermes-bots', status: 'loaded' } } as never)
  $fleetRoster.set({
    agents: profiles.map(profile => owner(profile)),
    sources: [{ connectionId: 'local', kind: 'local', label: 'Studio', reachable: true }]
  } as never)
  $lastRoster.set(roster(profiles) as never)
  $sessions.set(profiles.flatMap((profile, a) => [0, 1].map(i => chat(profile, a * 2 + i))))
}

const app = (client: QueryClient) => (
  <QueryClientProvider client={client}>
    <MemoryRouter>
      <StableNavigateProvider>
        <RootTooltipProvider>
          <SidebarProvider>
            <PortalSidebar
              currentView="chat"
              onArchiveSession={noop}
              onBranchSession={noop}
              onDeleteSession={noop}
              onLoadMoreSessions={noop}
              onManageCronJob={noop}
              onNavigate={noop}
              onNewSessionInWorkspace={noop}
              onNewSessionSplit={noop}
              onResumeSession={id => $selectedStoredSessionId.set(id)}
              onRetrySessions={noop}
              onTriggerCronJob={async () => undefined}
            />
          </SidebarProvider>
        </RootTooltipProvider>
      </StableNavigateProvider>
    </MemoryRouter>
  </QueryClientProvider>
)

const client = () => new QueryClient({ defaultOptions: { queries: { retry: false } } })

/** What the sidebar says and offers, without React's per-mount ids and a disclosure's inline styles. */
const picture = (container: HTMLElement) =>
  container.innerHTML
    .replace(/(id|aria-\w+|for)="[^"]*(?:«|_r_|radix-|DndDescribedBy|:r)[^"]*"/g, '$1="*"')
    .replace(/DndLiveRegion-\d+/g, '*')
    .replace(/ style="[^"]*"/g, '')
    .replace(/></g, '>\n<')
    .split('\n')

const STORES = [
  $sessions,
  $lastRoster,
  $botMeta,
  $screenState,
  $hiddenSidebarAgents,
  $portalAgentChatOrder,
  $sidebarAgentExpanded,
  $fleetRoster,
  $pinnedSessionIds,
  $sidebarShowArchived,
  $sidebarStatusFilter,
  $portalAgentOrderByMachine,
  $portalAgentProjects,
  $portalLocalProjectSessions,
  $portalOptimisticSessionProject,
  $portalProjectBackendSupport,
  $portalProjectExpanded,
  $portalProjectSessions,
  $portalSidebarStyle,
  $activeGatewayProfile,
  $connection,
  $gatewayState,
  $selectedStoredSessionId,
  $sessionProfilesTruncated,
  $sessionProfilesUsage,
  $unreadFinishedSessionIds,
  $sessionStates,
  $sessionTiles,
  $pluginRecords
] as { get: () => unknown; set: (value: never) => void }[]
const initial = STORES.map(store => store.get())

function reset() {
  cleanup()
  clearTypeTransitions()
  setSidebarOrdering('updated')
  STORES.forEach((store, i) => store.set(initial[i] as never))
}

beforeEach(() => {
  stubMenuDomApis()
  vi.useFakeTimers({ now: now * 1000, toFake: ['Date', 'performance'] })
})
afterEach(() => {
  everything.redraws = false
  reset()
  vi.useRealTimers()
})

/** mulberry32: the same events on every run, and in a failing seed's report. */
function random(seedValue: number) {
  let a = seedValue

  return (below: number) => {
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t

    return Math.floor((((t ^ (t >>> 14)) >>> 0) / 4294967296) * below)
  }
}

const edit = (id: string, change: Partial<SessionInfo>) =>
  $sessions.set($sessions.get().map(row => (row.id === id ? { ...row, ...change } : row)))
const cards = (container: HTMLElement) => [...container.querySelectorAll<HTMLElement>('[data-slot="agent-heading"]')]

/** One thing that happens to a sidebar in a working day. Returns its name for the report. */
function event(pick: (below: number) => number, profiles: string[], container: HTMLElement, step: number): string {
  const rows = $sessions.get()
  const row = rows[pick(rows.length)]
  const profile = profiles[pick(profiles.length)]
  const key = keyOf(profile)
  const toggle = <T,>(list: readonly T[], item: T) =>
    list.includes(item) ? list.filter(x => x !== item) : [...list, item]

  const events: Record<string, () => void> = {
    'a message': () => edit(row.id, { last_active: now + step, message_count: 3 + step }),
    'a new chat': () => $sessions.set([chat(profile, 100 + step, { last_active: now + step }), ...rows]),
    'a deleted chat': () => rows.length > 4 && $sessions.set(rows.filter(other => other !== row)),
    'a renamed chat': () => edit(row.id, { title: `Renamed ${step}` }),
    'a pinned chat': () => edit(row.id, { pinned: !row.pinned }),
    'an unread mark': () => edit(row.id, { unread: !row.unread }),
    'a finished chat': () => $unreadFinishedSessionIds.set(toggle($unreadFinishedSessionIds.get(), row.id)),
    'a running chat': () => {
      const { [`rt-${row.id}`]: live, ...rest } = $sessionStates.get()
      $sessionStates.set(
        live
          ? rest
          : ({
              ...rest,
              [`rt-${row.id}`]: { busy: true, messages: [], storedSessionId: row.id, turnStartedAt: now + step }
            } as never)
      )
    },
    'the same page again': () => $sessions.set(rows.map(other => ({ ...other }))),
    'the same agents again': () => $fleetRoster.set(structuredClone($fleetRoster.get())),
    'a machine rename': () =>
      $fleetRoster.set({
        ...$fleetRoster.get()!,
        sources: [{ connectionId: 'local', kind: 'local', label: `Studio ${step % 3}`, reachable: true }]
      } as never),
    'an agent answers for its projects': () =>
      $portalProjectBackendSupport.set({ ...$portalProjectBackendSupport.get(), [key]: pick(4) > 0 }),
    'a project': () =>
      $portalAgentProjects.set({
        ...$portalAgentProjects.get(),
        [key]: {
          projects: [{ createdAt: 1, id: `p-${profile}`, name: `Project ${step}`, path: '/loose' }],
          sessionProject: {}
        }
      }),
    'a chat filed in a project': () =>
      $portalOptimisticSessionProject.set({
        ...$portalOptimisticSessionProject.get(),
        [`${keyOf(row.profile!)}\0${row.id}`]: pick(2) ? `p-${row.profile}` : ''
      }),
    'a project page': () =>
      $portalProjectSessions.set({
        ...$portalProjectSessions.get(),
        [`${key}::p-${profile}`]: {
          failed: false,
          loading: pick(3) === 0,
          sessionCount: 1,
          sessionIds: [`${profile}-paged`],
          sessions: [chat(profile, 50, { id: `${profile}-paged`, title: `Paged ${step}` })]
        }
      }),
    'an opened project': () =>
      $portalProjectExpanded.set({
        ...$portalProjectExpanded.get(),
        [`p-${profile}`]: !$portalProjectExpanded.get()[`p-${profile}`]
      }),
    'one agent in the roster': () =>
      $lastRoster.set(
        $lastRoster.get().map(bot => (bot.name === profile ? { ...bot, description: `Does ${step}` } : bot))
      ),
    'a renamed agent': () =>
      $botMeta.set({ ...$botMeta.get(), [`local::${profile}`]: { title: `Agent ${step}` } } as never),
    'a pinned agent': () =>
      $botMeta.set({
        ...$botMeta.get(),
        [`local::${profile}`]: { pinned: !$botMeta.get()[`local::${profile}`]?.pinned }
      } as never),
    'a hidden agent': () => $hiddenSidebarAgents.set(toggle($hiddenSidebarAgents.get(), key)),
    'a folded agent': () =>
      $sidebarAgentExpanded.set({ ...$sidebarAgentExpanded.get(), [key]: $sidebarAgentExpanded.get()[key] === false }),
    'chat counts': () =>
      $sessionProfilesUsage.set({ ...$sessionProfilesUsage.get(), [profile]: { sessions: 2 + pick(9) } } as never),
    'older chats': () =>
      $sessionProfilesTruncated.set({ ...$sessionProfilesTruncated.get(), [profile]: pick(2) === 0 }),
    'an arranged list': () =>
      $portalAgentChatOrder.set({
        ...$portalAgentChatOrder.get(),
        [key]: {
          at: now + step,
          ids: rows
            .filter(other => other.profile === profile)
            .map(other => other.id)
            .reverse()
        }
      } as never),
    'another order': () => setSidebarOrdering((['updated', 'created', 'status', 'manual'] as const)[pick(4)]),
    'a status filter': () => $sidebarStatusFilter.set(pick(3) ? [] : (['unread'] as never)),
    'a clicked chat': () => $selectedStoredSessionId.set(row.id),
    'a tab': () =>
      $sessionTiles.set(pick(2) ? [] : ([{ ownerRoute: owner(profile), storedSessionId: row.id }] as never)),
    'another agent in front': () => $activeGatewayProfile.set(profile),
    'a dropped agent': () => {
      const [from, to] = [cards(container)[pick(3)], cards(container)[pick(3)]]
      const dataTransfer = { effectAllowed: '', setData: noop, types: ['application/x-hermes-portal-agent'] }

      if (from && to) {
        fireEvent.dragStart(from, { dataTransfer })
        // The list moves on while the card is in the air.
        act(() => edit(row.id, { last_active: now + step }))
        fireEvent.dragOver(to, { dataTransfer })
        fireEvent.drop(to, { dataTransfer })
        fireEvent.dragEnd(from, { dataTransfer })
      }
    },
    'another look': () => $portalSidebarStyle.set((['cards', 'slim', 'rows'] as const)[pick(3)] as never),
    'a lost connection': () => $gatewayState.set($gatewayState.get() === 'open' ? 'connecting' : 'open')
  }
  const all = Object.keys(events)
  const name = all[pick(all.length)]
  act(() => void events[name]())

  return name
}

describe('PortalSidebar while things happen', () => {
  /** The sidebar after each of a seed's events, with the event's name. */
  function play(seedValue: number, steps: number) {
    const profiles = names(4)
    const pick = random(seedValue)
    seed(profiles)
    const { container } = render(app(client()))
    const shown = Array.from({ length: steps }, (_, i) => ({
      event: event(pick, profiles, container, i + 1),
      picture: picture(container)
    }))
    reset()

    return shown
  }

  it.each([1, 2, 3, 4, 5, 6])('shows what it would show if every card always drew again (seed %i)', seedValue => {
    everything.redraws = true
    const expected = play(seedValue, 60)
    everything.redraws = false
    const shown = play(seedValue, 60)

    shown.forEach((step, i) => {
      const lately = expected.slice(Math.max(0, i - 5), i + 1).map(one => one.event)
      expect(step, `after ${lately.join(', ')}`).toEqual(expected[i])
    })
  })

  it.each([3, 10, 25])('draws no card for news about other agents, with %i agents', count => {
    const profiles = names(count)
    seed(profiles)
    // The last agent has no chats yet, like most agents of a big home.
    $sessions.set($sessions.get().filter(row => row.profile !== profiles.at(-1)))
    render(app(client()))
    const drawnBy = (happen: () => void) => {
      renders.cards = 0
      renders.lists = 0
      act(happen)

      return { ...renders }
    }

    // At launch every agent answers for its projects, one by one. The one without chats learns something.
    for (const profile of profiles) {
      expect(
        drawnBy(() =>
          $portalProjectBackendSupport.set({ ...$portalProjectBackendSupport.get(), [keyOf(profile)]: true })
        )
      ).toEqual({ cards: 0, lists: profile === profiles.at(-1) ? 1 : 0 })
    }

    // A message in one chat draws its agent's card, and the list with its two chats at most.
    const message = drawnBy(() => edit($sessions.get()[2].id, { last_active: now + 1 }))
    expect(message.cards).toBeLessThanOrEqual(1)
    expect(message.lists).toBeGreaterThan(0)
    expect(message.lists).toBeLessThanOrEqual(3)
    expect(
      drawnBy(() =>
        $lastRoster.set($lastRoster.get().map((bot, i) => (i === 1 ? { ...bot, description: 'New' } : bot)))
      )
    ).toEqual({ cards: 0, lists: 0 })
  })
})

it('an open project asks a signed-out machine for its older chats once, and lists them after the sign-in (#178429)', async () => {
  seed(['agent-00'])
  const { project } = createPortalProject(owner('agent-00'), 'Notes', 'older-1')!
  $portalProjectExpanded.set({ [project.id]: true })
  $sidebarAgentExpanded.set({ [keyOf('agent-00')]: true })
  const refusal = Object.assign(new Error('Sign in required'), {
    name: 'GatewayReauthRequiredError',
    needsOauthLogin: true
  })
  // Refused after a real wait, as over the network: an instant refusal would let a loop starve this test's timers.
  getSession.mockImplementation(() => new Promise((_, reject) => setTimeout(() => reject(refusal), 5)))
  const { container } = render(app(client()))
  await act(() => new Promise(resolve => setTimeout(resolve, 200)))
  expect(getSession).toHaveBeenCalledTimes(1)

  getSession.mockResolvedValue(chat('agent-00', 9, { id: 'older-1', title: 'Older notes' }))
  machineSignedIn('local')
  await act(() => new Promise(resolve => setTimeout(resolve, 50)))
  expect(getSession).toHaveBeenCalledTimes(2)
  expect(container.textContent).toContain('Older notes')
})
