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

  it('shows exact total badge (80) and Load older button when hasMore is true, and invokes load-older callback', () => {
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
        renderChats={rows => (
          <ul>
            {rows.map(r => (
              <li key={r.id}>{r.title}</li>
            ))}
          </ul>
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
})
