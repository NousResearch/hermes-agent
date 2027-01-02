// @vitest-environment jsdom
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { useState } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import type { SessionInfo } from '@/hermes'
import { en } from '@/i18n/en'
import { createClientSessionState } from '@/lib/chat-runtime'
import { agentSidebarKey } from '@/store/agent-sidebar-preferences'
import { $portalNonExplicitShelfSessions, setPortalNonExplicitShelfSessions } from '@/store/portal-projects'
import { $activeGatewayProfile } from '@/store/profile'
import { $activeSessionId, $selectedStoredSessionId, $sessions, $unreadFinishedSessionIds } from '@/store/session'
import { $stalledSessionIds, clearAllSessionStates, publishSessionState } from '@/store/session-states'
import { $subagentsBySession, type SubagentProgress } from '@/store/subagents'
import { makeSessionInfo } from '@/test/session-info'

import { SimplifiedSessionList } from '../simplified-session-list'

import {
  AGENT_CHAT_CAP,
  AGENT_CHAT_STEP,
  agentChatCount,
  capAgentChats,
  computeAgentChatLimits,
  computeShowMoreStep,
  MAX_FOLDED_UNREAD_KEEP
} from './agent-chat-cap'

const noop = () => {}

const chats: SessionInfo[] = Array.from({ length: 6 }, (_, index) =>
  makeSessionInfo({ id: `chat-${index}`, connection_id: 'local', profile: 'default', title: `Chat ${index}` })
)

/** Rows with a real message so only the state under test claims their dot. */
const unreadChats = (count = 8): SessionInfo[] =>
  Array.from({ length: count }, (_, index) =>
    makeSessionInfo({
      connection_id: 'local',
      id: `unread-${index}`,
      message_count: 1,
      profile: 'default',
      title: `Chat ${index}`
    })
  )

const subagent = (status: SubagentProgress['status']): SubagentProgress => ({
  filesRead: [],
  filesWritten: [],
  goal: 'do a thing',
  id: 'sub-1',
  parentId: null,
  startedAt: 0,
  status,
  stream: [],
  taskCount: 1,
  taskIndex: 0,
  updatedAt: 0
})

function AgentChats({
  activeSessionId = null,
  owner,
  searching = false,
  sessions = chats
}: {
  activeSessionId?: null | string
  owner?: string
  searching?: boolean
  sessions?: SessionInfo[]
}) {
  const [showAll, setShowAll] = useState(false)

  return (
    <MemoryRouter>
      <StableNavigateProvider>
        <RootTooltipProvider>
          <SimplifiedSessionList
            activeSessionId={activeSessionId}
            ambiguousIds={new Set()}
            cap={{ limit: AGENT_CHAT_CAP, onToggle: () => setShowAll(!showAll), owner, showAll }}
            onArchiveSession={noop}
            onBranchSession={noop}
            onDeleteSession={noop}
            onResumeSession={noop}
            onUpdate={noop}
            pinnedIds={new Set()}
            searching={searching}
            sessions={sessions}
          />
        </RootTooltipProvider>
      </StableNavigateProvider>
    </MemoryRouter>
  )
}

const titles = () => screen.queryAllByText(/^Chat \d$/).map(node => node.textContent)

/** A paged agent: Show more steps the loaded window, while Load more reveals everything already
 *  loaded plus the next page, as the sidebar's own load cap does (portal-sidebar `agentLoadMore`). */
function PagedAgentChats({ initialChats, onLoadMore }: { initialChats: SessionInfo[]; onLoadMore: () => void }) {
  const [sessions, setSessions] = useState(initialChats)
  const [extra, setExtra] = useState(0)

  return (
    <MemoryRouter>
      <StableNavigateProvider>
        <RootTooltipProvider>
          <SimplifiedSessionList
            activeSessionId={null}
            ambiguousIds={new Set()}
            cap={{
              extra,
              limit: AGENT_CHAT_CAP,
              loadMore: {
                loading: false,
                onLoad: () => {
                  setExtra(current => Math.max(current, sessions.length - AGENT_CHAT_CAP) + AGENT_CHAT_STEP)
                  onLoadMore()
                  setSessions(current => [
                    ...current,
                    makeSessionInfo({
                      id: `chat-${current.length}`,
                      connection_id: 'local',
                      profile: 'default',
                      title: `Chat ${current.length}`
                    })
                  ])
                }
              },
              onShowLess: () => setExtra(0),
              onShowMore: () => setExtra(current => current + 1),
              onToggle: () => setExtra(0),
              showAll: false
            }}
            onArchiveSession={noop}
            onBranchSession={noop}
            onDeleteSession={noop}
            onResumeSession={noop}
            onUpdate={noop}
            pinnedIds={new Set()}
            searching={false}
            sessions={sessions}
          />
        </RootTooltipProvider>
      </StableNavigateProvider>
    </MemoryRouter>
  )
}

beforeEach(() => {
  clearAllSessionStates()
  $portalNonExplicitShelfSessions.set({})
  $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
  $activeGatewayProfile.set('default')
  $selectedStoredSessionId.set(null)
  $activeSessionId.set(null)
  $sessions.set([])
  $stalledSessionIds.set([])
  $subagentsBySession.set({})
  $unreadFinishedSessionIds.set([])
})

afterEach(cleanup)

describe('capAgentChats', () => {
  it('keeps the most recent rows and any later row that must stay in reach, in order', () => {
    expect(capAgentChats([1, 2, 3, 4, 5], 2, row => row === 4)).toEqual([1, 2, 4])
    expect(capAgentChats([1, 2], 3, () => false)).toEqual([1, 2])
  })

  it('bounds soft-kept unread rows so unread bursts never swallow sibling agents', () => {
    expect(
      capAgentChats([1, 2, 3, 4, 5, 6, 7, 8], 3, () => false, {
        maxSoftKeep: 2,
        softKeep: row => row >= 4
      })
    ).toEqual([1, 2, 3, 4, 5])
  })

  it('does not spend limit slots on uncounted rows such as open provisional drafts', () => {
    const rows = [
      { id: 'draft-1', provisional: true },
      { id: 'chat-0', provisional: false },
      { id: 'chat-1', provisional: false },
      { id: 'chat-2', provisional: false },
      { id: 'chat-3', provisional: false }
    ]

    expect(
      capAgentChats(rows, 3, row => row.provisional, {
        uncounted: row => row.provisional
      }).map(row => row.id)
    ).toEqual(['draft-1', 'chat-0', 'chat-1', 'chat-2'])

    // An uncounted row that is not kept is omitted without advancing the stored-chat count.
    expect(
      capAgentChats(rows, 3, () => false, {
        uncounted: row => row.provisional
      }).map(row => row.id)
    ).toEqual(['chat-0', 'chat-1', 'chat-2'])
  })
})

describe('computeAgentChatLimits', () => {
  it('falls back to AGENT_CHAT_CAP when height is unmeasured', () => {
    expect(
      computeAgentChatLimits({
        availableHeight: 0,
        collapsedAgentCount: 0,
        groupRows: 0,
        machineCount: 1,
        openAgents: [{ key: 'a', count: 12 }],
        pinnedRows: 0
      })
    ).toEqual({ a: AGENT_CHAT_CAP })
  })

  it('water-fills a single agent across the entire tall sidebar with no arbitrary ceiling', () => {
    const limits = computeAgentChatLimits({
      availableHeight: 1100,
      collapsedAgentCount: 0,
      groupRows: 0,
      machineCount: 1,
      openAgents: [{ key: 'a', count: 30, active: true }],
      pinnedRows: 0
    })
    expect(limits.a).toBeGreaterThan(20)
  })

  it('water-fills a measured Agents viewport with its unpinned chats', () => {
    const limits = computeAgentChatLimits({
      agentsViewportHeight: 520,
      availableHeight: 0,
      collapsedAgentCount: 0,
      groupRows: 0,
      machineCount: 1,
      openAgents: [{ key: 'default', count: 40, active: true }],
      pinnedRows: 4
    })

    // 520px viewport − (40px machine header + 69px agent card + 8px buffer) leaves 403px of rows:
    // ten 40px rows. Three chats and the fold row are the baseline, so six spare chats water-fill.
    expect(limits.default).toBe(9)
  })

  it('keeps sibling agents above the fold by accounting for real card chrome and Bot Screen rows', () => {
    const withBotScreens = computeAgentChatLimits({
      availableHeight: 820,
      botScreenRows: 3,
      collapsedAgentCount: 0,
      groupRows: 0,
      machineCount: 1,
      openAgents: [
        { key: 'default', count: 25, active: true },
        { key: 'ops', count: 12 },
        { key: 'scout', count: 8 }
      ],
      pinnedRows: 0
    })
    expect(withBotScreens).toEqual({ default: AGENT_CHAT_CAP, ops: AGENT_CHAT_CAP, scout: AGENT_CHAT_CAP })

    const roomyNoScreens = computeAgentChatLimits({
      availableHeight: 900,
      collapsedAgentCount: 0,
      groupRows: 0,
      machineCount: 1,
      openAgents: [
        { key: 'small', count: 1 },
        { key: 'busy', count: 25, active: true },
        { key: 'other', count: 18 }
      ],
      pinnedRows: 0
    })
    // Water-fills spare rows round-robin across busy + other without overflowing the 900px budget
    expect(roomyNoScreens.busy).toBeGreaterThanOrEqual(roomyNoScreens.other)
    expect(roomyNoScreens.busy + roomyNoScreens.other).toBeLessThanOrEqual(16)

    const tight = computeAgentChatLimits({
      availableHeight: 280,
      collapsedAgentCount: 0,
      groupRows: 0,
      machineCount: 1,
      openAgents: [
        { key: 'a', count: 10 },
        { key: 'b', count: 10 }
      ],
      pinnedRows: 2
    })
    expect(tight).toEqual({ a: AGENT_CHAT_CAP, b: AGENT_CHAT_CAP })
  })

  it('never hides a single lone overflow chat behind a Show all button', () => {
    const limits = computeAgentChatLimits({
      availableHeight: 280,
      collapsedAgentCount: 0,
      groupRows: 0,
      machineCount: 1,
      openAgents: [{ key: 'a', count: AGENT_CHAT_CAP + 1 }],
      pinnedRows: 2
    })
    expect(limits.a).toBe(AGENT_CHAT_CAP + 1)
  })

  it.each([400, 480, 560, 640, 720])('never hands out more rows than %ipx hold, fold rows included', height => {
    for (const folders of [[4], [4, 4], [5, 25, 25], [2, 4, 9]]) {
      const openAgents = [
        { count: 25, key: 'loose' },
        ...folders.map((count, i) => ({ count, folder: true, key: `folder-${i}` }))
      ]
      const limits = computeAgentChatLimits({
        agentsViewportHeight: height,
        availableHeight: height,
        collapsedAgentCount: 0,
        groupRows: 0,
        machineCount: 1,
        openAgents,
        pinnedRows: 0
      })
      const drawn = (rows: (key: string) => number) =>
        openAgents.reduce((sum, { count, key }) => sum + Math.min(count, rows(key)) + (count > rows(key) ? 1 : 0), 0)
      // 69px card, 40px machine and 8px buffer around 40px rows; below that every list still gets its floor.
      const budget = Math.floor((height - 69 - 40 - 8) / 40)
      const floor = drawn(key => (openAgents.find(list => list.key === key)!.count === 4 ? 4 : AGENT_CHAT_CAP))

      expect(drawn(key => limits[key]!)).toBeLessThanOrEqual(Math.max(budget, floor))
    }
  })
})

describe("an agent card's chats", () => {
  it.each([null, 'remote-gw'])('keeps a running chat of the agent on %s whose row names no machine', connectionId => {
    const owner = { connectionId, profile: 'default' }
    const rows = chats.map(row => ({ ...row, connection_id: undefined }))
    $apiRequestScope.set({ connectionId: 'remote-gw', profile: 'default' })
    setPortalNonExplicitShelfSessions(owner, [{ ...rows[4]!, is_running: true }])
    render(<AgentChats owner={agentSidebarKey(owner)} sessions={rows} />)
    expect(titles()).toEqual(['Chat 0', 'Chat 1', 'Chat 2', 'Chat 4'])
    cleanup()
    render(<AgentChats owner={agentSidebarKey({ ...owner, connectionId: 'third' })} sessions={rows} />)
    expect(titles()).toEqual(['Chat 0', 'Chat 1', 'Chat 2'])
  })

  it('shows the three most recent, then Show more, then Show less', () => {
    render(<AgentChats />)
    expect(titles()).toEqual(['Chat 0', 'Chat 1', 'Chat 2'])

    fireEvent.click(screen.getByRole('button', { name: /Show more/ }))
    expect(titles()).toHaveLength(6)

    fireEvent.click(screen.getByRole('button', { name: en.simplifiedAgents.showFewerChats }))
    expect(titles()).toHaveLength(3)
  })

  it('states how many older chats Show more folds when every chat is already loaded', () => {
    render(<AgentChats />)
    expect(screen.getByRole('button', { name: 'Show more (3)' })).toBeTruthy()
  })

  it('states a floor on the resting Show more and exposes Load more after one expansion (HADESK-837)', () => {
    const loadMore = vi.fn()
    render(<PagedAgentChats initialChats={chats} onLoadMore={loadMore} />)

    // At rest the single row tells how many older chats are already here, and that more exist.
    expect(screen.getByRole('button', { name: 'Show more (3+)' })).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Load more' })).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: /^Show more/ }))
    expect(titles()).toHaveLength(4)
    expect(screen.getByRole('button', { name: 'Show more (2+)' })).toBeTruthy()

    // One expansion is enough: Load more pages in the rest now instead of four more Show more clicks.
    const loadMoreButton = screen.getByRole('button', { name: 'Load more' })
    expect(loadMoreButton.hasAttribute('data-load-more')).toBe(true)
    fireEvent.click(loadMoreButton)

    expect(loadMore).toHaveBeenCalledTimes(1)
    expect(titles()).toHaveLength(7)
    expect(titles()).toContain('Chat 6')
    expect(screen.queryByRole('button', { name: /^Show more/ })).toBeNull()
  })

  it('keeps the open chat in the card even when it is older than the cap', () => {
    render(<AgentChats activeSessionId="chat-5" />)
    expect(titles()).toEqual(['Chat 0', 'Chat 1', 'Chat 2', 'Chat 5'])
  })

  it('keeps chats opened from past the fold after the user moves on, newest two, until Show less', () => {
    const { rerender } = render(<AgentChats activeSessionId="chat-3" />)

    rerender(<AgentChats activeSessionId="chat-4" />)
    rerender(<AgentChats activeSessionId="chat-5" />)
    rerender(<AgentChats activeSessionId="chat-0" />)
    expect(titles()).toEqual(['Chat 0', 'Chat 1', 'Chat 2', 'Chat 4', 'Chat 5'])

    fireEvent.click(screen.getByRole('button', { name: /Show more/ }))
    fireEvent.click(screen.getByRole('button', { name: en.simplifiedAgents.showFewerChats }))
    expect(titles()).toEqual(['Chat 0', 'Chat 1', 'Chat 2'])
  })

  it('forgets the chat open at Show less once the user moves on', () => {
    const { rerender } = render(<AgentChats activeSessionId="chat-5" />)

    fireEvent.click(screen.getByRole('button', { name: /Show more/ }))
    fireEvent.click(screen.getByRole('button', { name: en.simplifiedAgents.showFewerChats }))
    expect(titles()).toEqual(['Chat 0', 'Chat 1', 'Chat 2', 'Chat 5'])

    rerender(<AgentChats activeSessionId="chat-0" />)
    expect(titles()).toEqual(['Chat 0', 'Chat 1', 'Chat 2'])

    // Opened again later, it is remembered again.
    rerender(<AgentChats activeSessionId="chat-5" />)
    rerender(<AgentChats activeSessionId="chat-1" />)
    expect(titles()).toEqual(['Chat 0', 'Chat 1', 'Chat 2', 'Chat 5'])
  })

  it('keeps an opened unread chat in place once it is read and the user moves on', () => {
    const unread = chats.map((row, index) => (index === 4 ? { ...row, unread: true } : row))
    const { rerender } = render(<AgentChats sessions={unread} />)
    expect(titles()).toEqual(['Chat 0', 'Chat 1', 'Chat 2', 'Chat 4'])

    rerender(<AgentChats activeSessionId="chat-4" sessions={chats} />)
    rerender(<AgentChats activeSessionId="chat-1" sessions={chats} />)
    expect(titles()).toEqual(['Chat 0', 'Chat 1', 'Chat 2', 'Chat 4'])
  })

  it('lifts only recent unread chats above newer read ones', () => {
    const hour = 60 * 60 * 1000
    // Newest first, one chat every `step`, the oldest one unread.
    const spaced = (step: number) =>
      chats.map((row, index) => ({
        ...row,
        last_active: Math.floor((Date.now() - index * step) / 1000),
        unread: index === 5
      }))

    render(<AgentChats sessions={spaced(3 * hour)} />)
    expect(titles()).toEqual(['Chat 0', 'Chat 1', 'Chat 2', 'Chat 5'])

    cleanup()
    render(<AgentChats sessions={spaced(72 * hour)} />)
    expect(titles()).toEqual(['Chat 0', 'Chat 1', 'Chat 2'])
  })

  it('bounds backend-unread chats past the cap to the folded unread allowance', () => {
    const rows = unreadChats().map((row, index) => (index >= 3 ? { ...row, unread: true } : row))
    $sessions.set(rows)

    render(<AgentChats sessions={rows} />)

    expect(titles()).toEqual(['Chat 0', 'Chat 1', 'Chat 2', 'Chat 3', 'Chat 4'])
    expect(titles().filter(title => Number(title.slice(5)) >= 3)).toHaveLength(MAX_FOLDED_UNREAD_KEEP)
    expect(screen.getByRole('button', { name: /Show more/ })).toBeTruthy()
  })

  it('bounds client-unread chats past the cap to the folded unread allowance', () => {
    const rows = unreadChats()
    $sessions.set(rows)
    $unreadFinishedSessionIds.set(rows.slice(3).map(row => row.id))

    render(<AgentChats sessions={rows} />)

    expect(titles()).toEqual(['Chat 0', 'Chat 1', 'Chat 2', 'Chat 3', 'Chat 4'])
    expect(titles().filter(title => Number(title.slice(5)) >= 3)).toHaveLength(MAX_FOLDED_UNREAD_KEEP)
    expect(screen.getByRole('button', { name: /Show more/ })).toBeTruthy()
  })

  it('keeps selected chats and chats with a live turn past the cap', () => {
    const rows = unreadChats(9)
    $sessions.set(rows)

    publishSessionState('rt-working', { ...createClientSessionState('unread-3'), busy: true })
    publishSessionState('rt-stalled', { ...createClientSessionState('unread-4'), busy: true })
    $stalledSessionIds.set(['unread-4'])
    publishSessionState('rt-background', createClientSessionState('unread-5'))
    $subagentsBySession.set({ 'rt-background': [subagent('running')] })
    publishSessionState('rt-needs-input', { ...createClientSessionState('unread-6'), needsInput: true })

    render(<AgentChats activeSessionId="unread-7" sessions={rows} />)

    expect(titles()).toEqual(['Chat 0', 'Chat 1', 'Chat 2', 'Chat 3', 'Chat 4', 'Chat 5', 'Chat 6', 'Chat 7'])
    expect(screen.getByRole('button', { name: /Show more/ })).toBeTruthy()
  })

  it('does not let draft chats bypass the folded cap', () => {
    const rows = unreadChats().map(row => ({ ...row, message_count: 0 }))
    $sessions.set(rows)
    rows.forEach(row => publishSessionState(`rt-${row.id}`, createClientSessionState(row.id)))

    render(<AgentChats sessions={rows} />)

    expect(titles()).toEqual(['Chat 0', 'Chat 1', 'Chat 2'])
    expect(screen.getByRole('button', { name: /Show more/ })).toBeTruthy()
  })

  it('lists every match while searching, with no Show more row', () => {
    render(<AgentChats searching />)
    expect(titles()).toHaveLength(6)
    expect(screen.queryByRole('button', { name: /Show more/ })).toBeNull()
  })

  it('offers no Show more row when the chats it keeps in reach are already every chat', () => {
    const rows = chats.slice(0, 4).map((row, index) => (index === 3 ? { ...row, unread: true } : row))

    render(<AgentChats sessions={rows} />)
    expect(titles()).toHaveLength(4)
    expect(screen.queryByRole('button', { name: /Show more/ })).toBeNull()
  })

  it('offers no Show more row when everything fits', () => {
    render(<AgentChats sessions={chats.slice(0, 3)} />)
    expect(screen.queryByRole('button', { name: /Show more/ })).toBeNull()
  })

  it('steps +10 chats at a time with paired Show less and snaps to all when <= 12 remain', () => {
    const manyChats: SessionInfo[] = Array.from({ length: 24 }, (_, index) =>
      makeSessionInfo({ id: `chat-${index}`, connection_id: 'local', profile: 'default', title: `Chat ${index}` })
    )

    function SteppedAgentChats() {
      const [extra, setExtra] = useState(0)

      return (
        <MemoryRouter>
          <StableNavigateProvider>
            <RootTooltipProvider>
              <SimplifiedSessionList
                activeSessionId={null}
                ambiguousIds={new Set()}
                cap={{
                  extra,
                  limit: 3,
                  showAll: false,
                  onShowLess: () => setExtra(0),
                  onShowMore: () =>
                    setExtra(current => {
                      const remaining = Math.max(0, manyChats.length - (3 + current))

                      return current + computeShowMoreStep(remaining)
                    }),
                  onToggle: () => setExtra(current => (current > 0 ? 0 : manyChats.length))
                }}
                onArchiveSession={noop}
                onBranchSession={noop}
                onDeleteSession={noop}
                onResumeSession={noop}
                onUpdate={noop}
                pinnedIds={new Set()}
                searching={false}
                sessions={manyChats}
              />
            </RootTooltipProvider>
          </StableNavigateProvider>
        </MemoryRouter>
      )
    }

    render(<SteppedAgentChats />)
    expect(screen.queryAllByText(/^Chat \d+$/)).toHaveLength(3)
    expect(screen.queryByRole('button', { name: en.simplifiedAgents.showFewerChats })).toBeNull()

    // Step 1: 3 -> 13 (21 hidden -> > 12 -> stepped "+10")
    fireEvent.click(screen.getByRole('button', { name: /Show more/ }))
    expect(screen.queryAllByText(/^Chat \d+$/)).toHaveLength(13)
    // Paired Show less is immediately available without dumping all 24 chats
    expect(screen.getByRole('button', { name: en.simplifiedAgents.showFewerChats })).toBeTruthy()

    // Step 2: 11 remain (<= 12) -> snaps straight to all 24
    fireEvent.click(screen.getByRole('button', { name: /Show more/ }))
    expect(screen.queryAllByText(/^Chat \d+$/)).toHaveLength(24)
    // Show less collapses cleanly back to 3
    fireEvent.click(screen.getByRole('button', { name: en.simplifiedAgents.showFewerChats }))
    expect(screen.queryAllByText(/^Chat \d+$/)).toHaveLength(3)
  })
})

describe('agentChatCount', () => {
  it('states the loaded chats when the list holds all of them', () => {
    expect(agentChatCount(134, false)).toEqual({ value: 134, more: false })
  })

  it("states the profile's own count when the backend sends one, the chats past the page included", () => {
    expect(agentChatCount(134, true, 1873)).toEqual({ value: 1873, more: false })
    // A chat listed before the count catches up is still counted.
    expect(agentChatCount(4, false, 3)).toEqual({ value: 4, more: false })
  })

  it('states a floor that a new chat does not move when more chats exist than are loaded', () => {
    expect(agentChatCount(134, true)).toEqual({ value: 100, more: true })
    expect(agentChatCount(135, true)).toEqual(agentChatCount(134, true))
  })
})

const COMPACT_SELECTOR = ":root[data-shell='portal'][data-portal-density='compact']"
const tokenCss = (name: string) => readFileSync(resolve(process.cwd(), `src/app/redesign/tokens/${name}.css`), 'utf8')

/** Brace depth at the selector: 0 means it sits at the top level, outside every at-rule. */
function braceDepthBefore(css: string, index: number) {
  let depth = 0

  for (const ch of css.slice(0, index)) {
    depth += ch === '{' ? 1 : ch === '}' ? -1 : 0
  }

  return depth
}

describe('Compact density', () => {
  it.each(['sidebar', 'space'])('%s tokens apply an explicit Compact choice on every pointer', name => {
    const css = tokenCss(name)
    const index = css.indexOf(COMPACT_SELECTOR)

    expect(index).toBeGreaterThan(-1)
    expect(braceDepthBefore(css, index)).toBe(0)
    // A pointer or hover gate would leave Compact out on touch, pen and coarse devices.
    expect(css).not.toContain('(pointer: fine)')
    expect(css).not.toContain('(hover: hover)')
  })
})
