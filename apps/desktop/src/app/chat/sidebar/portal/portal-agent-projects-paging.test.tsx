import { fireEvent, render, screen } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { SimplifiedAgent } from '@/app/chat/sidebar/use-simplified-agents'
import type { SessionInfo } from '@/types/hermes'

const gatewayMock = vi.hoisted(() => ({
  requestGatewayForAgent: vi.fn()
}))

vi.mock('@/store/gateway', async importOriginal => {
  const actual = await importOriginal<Record<string, unknown>>()
  return {
    ...actual,
    requestGatewayForAgent: gatewayMock.requestGatewayForAgent
  }
})

import { PortalAgentProjects } from '@/app/chat/sidebar/portal/portal-agent-projects'
import { EnteredProjectContent } from '@/app/chat/sidebar/projects/entered-content'
import type { SidebarProjectTree } from '@/app/chat/sidebar/projects/workspace-groups'
import {
  $portalAgentProjects,
  $portalProjectExpanded,
  $portalProjectSessions,
  type PortalProject
} from '@/store/portal-projects'

const owner = { connectionId: 'local', profile: 'default' }
const agent = {
  connectionId: 'local',
  gateway: 'local',
  id: '["local","default"]',
  isPrimary: true,
  label: 'Hermes',
  profile: 'default'
} as unknown as SimplifiedAgent

const project: PortalProject = {
  archived: false,
  backend: true,
  createdAt: 1,
  id: 'p_big',
  name: 'Big Project',
  path: '/repo'
}

function makeRows(start: number, count: number): SessionInfo[] {
  return Array.from({ length: count }, (_, idx) => {
    const n = start - idx
    return {
      cwd: '/repo',
      ended_at: null,
      id: `s-${n}`,
      input_tokens: 0,
      is_active: false,
      last_active: 1_700_000_000 + n * 10,
      message_count: 2,
      model: 'test-model',
      output_tokens: 0,
      preview: `preview ${n}`,
      project_id: 'p_big',
      source: 'desktop',
      started_at: 1_700_000_000 + n * 10,
      title: `Chat #${n}`,
      tool_call_count: 0
    }
  })
}

describe('PortalAgentProjects S4 Load older flow', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    $portalAgentProjects.set({ 'local::default': { projects: [project], sessionProject: {} } })
    $portalProjectExpanded.set({ p_big: true })
    $portalProjectSessions.set({})
  })

  it('shows exact total badge (80) and hands the chat list its older pages when hasMore is true', () => {
    const page1 = makeRows(80, 25)
    const onLoadOlder = vi.fn()

    render(
      <PortalAgentProjects
        agent={agent}
        allAgentSessionIds={[]}
        gatewayOpen
        onLoadOlderProject={onLoadOlder}
        owner={owner}
        projectCounts={new Map([['p_big', 80]])}
        projectHasMore={new Map([['p_big', true]])}
        projectHydrated={new Map([['p_big', true]])}
        projectLoading={new Map([['p_big', false]])}
        projectLoadingMore={new Map([['p_big', false]])}
        projects={[project]}
        renderChats={(rows, _tags, fold) => (
          <>
            {rows.length} rows
            {fold?.hasMore && <button onClick={fold.onLoadOlder}>Load older</button>}
          </>
        )}
        searching={false}
        sessionsByProject={new Map([['p_big', page1]])}
      />
    )

    expect(screen.getByText('80')).toBeTruthy()
    const loadOlder = screen.getByRole('button', { name: /load older/i })
    expect(loadOlder).toBeTruthy()
    fireEvent.click(loadOlder)
    expect(onLoadOlder).toHaveBeenCalledWith('p_big')
  })

  it('EnteredProjectContent preserves the 25-row page boundary even when liveSessions holds 50 rows', () => {
    const page1 = makeRows(80, 25)
    const deepRunning = { ...makeRows(5, 1)[0], is_active: true }
    const flat50 = makeRows(80, 50)
    const tree: SidebarProjectTree = {
      hasMore: true,
      id: 'p_big',
      isAuto: false,
      label: 'Big Project',
      nextCursor: 'cur-1',
      // Captured pre-shelf page tail (Chat #56) stays intact even when deepRunning (#5) is already in repos.
      pageTail: { id: 's-56', ts: 1_700_000_000 + 56 * 10 },
      path: '/repo',
      repos: [
        {
          groups: [
            {
              id: '/repo::branch::main',
              isMain: true,
              label: 'main',
              path: '/repo',
              sessions: [...page1, deepRunning]
            }
          ],
          id: '/repo',
          label: 'repo',
          path: '/repo',
          sessionCount: 80
        }
      ],
      sessionCount: 80,
      sessionIds: page1.map(r => r.id),
      shelfSessions: [deepRunning]
    }

    render(
      <EnteredProjectContent
        liveSessions={flat50}
        paging={{ hasMore: true, loadOlder: vi.fn(), loadingMore: false }}
        project={tree}
        renderRows={rows => (
          <ul>
            {rows.map(r => (
              <li key={r.id}>{r.title}</li>
            ))}
          </ul>
        )}
      />
    )

    expect(screen.getByText('Chat #80')).toBeTruthy()
    // 5 initial visible rows + 21 remaining = 26 (25 page-1 rows + 1 deepRunning shelf row; NOT widened to 50).
    const showMore = screen.getByRole('button', { name: /show 21 more in main/i })
    fireEvent.click(showMore)
    expect(screen.getByText('Chat #56')).toBeTruthy()
    expect(screen.getByText('Chat #5')).toBeTruthy()
    expect(screen.queryByText('Chat #55')).toBeNull()
  })

  it('keeps a project with unexplored older pages visible while filtering even when page 1 has 0 matches', () => {
    const onLoadOlder = vi.fn()

    render(
      <PortalAgentProjects
        agent={agent}
        allAgentSessionIds={[]}
        gatewayOpen
        onLoadOlderProject={onLoadOlder}
        owner={owner}
        projectCounts={new Map([['p_big', 0]])}
        projectHasMore={new Map([['p_big', true]])}
        projectHydrated={new Map([['p_big', true]])}
        projectLoading={new Map([['p_big', false]])}
        projectLoadingMore={new Map([['p_big', false]])}
        projects={[project]}
        renderChats={rows => (
          <ul>
            {rows.map(r => (
              <li key={r.id}>{r.title}</li>
            ))}
          </ul>
        )}
        searching
        sessionsByProject={new Map([['p_big', []]])}
      />
    )

    expect(screen.getByText('Big Project')).toBeTruthy()
    const loadOlder = screen.getByRole('button', { name: /load older/i })
    fireEvent.click(loadOlder)
    expect(onLoadOlder).toHaveBeenCalledWith('p_big')
  })
})
