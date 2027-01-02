import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { renderHook } from '@testing-library/react'
import type { ComponentProps } from 'react'
import { afterEach, beforeEach, expect, it } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import type { SessionInfo } from '@/hermes'
import { $connectionsRegistry } from '@/store/connections'
import { $fleetRoster } from '@/store/fleet-roster'
import { setSidebarHideMessaging } from '@/store/layout'
import { mergePortalProjectView, type PortalProject } from '@/store/portal-projects'
import { $profiles } from '@/store/profile'
import { $messagingPlatformTotals, $messagingSessions, $messagingTruncated, $sessions } from '@/store/session'
import { makeSessionInfo } from '@/test/session-info'

import { useAgentSidebar } from '../use-agent-sidebar'

import { bucketAgentSessions } from './agent-session-buckets'
import type { PortalSidebar } from './portal-sidebar'

// Chats started on Desktop that Signal continues. Both agents hold one with the same id (a copied profile).
const moved = (profile: string, id = 'copied') =>
  makeSessionInfo({
    created_source: 'desktop',
    cwd: '/work/trip',
    id,
    last_active: 2_000,
    message_count: 2,
    profile,
    source: 'signal',
    started_at: 2_000,
    title: id
  })

const sidebar = () =>
  renderHook(
    () =>
      useAgentSidebar({
        onLoadMoreMessaging: async () => {},
        onLoadMoreSessions: () => {}
      } as unknown as ComponentProps<typeof PortalSidebar>),
    { wrapper: ({ children }) => <QueryClientProvider client={new QueryClient()}>{children}</QueryClientProvider> }
  ).result.current

beforeEach(() => {
  $connectionsRegistry.set(null)
  $fleetRoster.set(null)
  $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
  $profiles.set([
    { name: 'default', is_default: true },
    { name: 'research', is_default: false }
  ] as typeof $profiles.value)
  $sessions.set([])
  $messagingPlatformTotals.set({})
})

afterEach(() => {
  setSidebarHideMessaging(false)
  $messagingSessions.set([])
  $messagingTruncated.set(false)
})

it('keeps Load older while every loaded chat of a platform was started here (#173114)', () => {
  $messagingSessions.set([moved('default'), moved('research')])
  $messagingTruncated.set(true)

  const { agentHasMore, agents, rows } = sidebar()

  expect(rows.map(row => [row.profile, row.id]).sort()).toEqual([
    ['default', 'copied'],
    ['research', 'copied']
  ])
  expect(agents.agents.map(agent => agentHasMore(agent))).toEqual([true, true])
})

it('drops Load older once the platform total is loaded, moved chats included', () => {
  $messagingSessions.set([moved('default'), moved('default', 'second')])
  $messagingPlatformTotals.set({ 'all:signal': 2 })

  const { agentHasMore, agents } = sidebar()

  expect(agents.agents.some(agent => agentHasMore(agent))).toBe(false)
})

it('still lists them with messaging chats hidden', () => {
  $messagingSessions.set([moved('default'), moved('research'), makeSessionInfo({ id: 'born-there', source: 'signal' })])
  setSidebarHideMessaging(true)

  expect(sidebar().rows.map(row => row.id)).toEqual(['copied', 'copied'])
})

it('counts a moved chat once in its project, beside the total the gateway gives without it', () => {
  const owner = { connectionId: 'local', profile: 'default' }
  const project: PortalProject = {
    archived: false,
    backend: true,
    createdAt: 1,
    id: 'trip',
    name: 'Trip',
    path: '/work/trip'
  }
  const agentProjects = { projects: [project], sessionProject: {} }
  const row: SessionInfo = { ...moved('default'), project_id: null }
  const { loadedByProject } = bucketAgentSessions([row], {
    agentProjects,
    backendSupportsProjectId: true,
    draftsLoose: false,
    optimisticMap: {},
    owner
  })
  const older = makeSessionInfo({ cwd: '/work/trip', id: 'older', message_count: 2, started_at: 1_000 })

  const view = mergePortalProjectView({
    agentProjects,
    allAgentSessionsById: new Map([[row.id, row]]),
    archivedIds: new Set(),
    backendEntry: {
      failed: false,
      hasMore: true,
      loading: false,
      paged: true,
      sessionCount: 30,
      sessionIds: ['older'],
      sessions: [older]
    },
    backendSupportsProjectId: true,
    isPinned: () => false,
    loadedProjectSessions: loadedByProject.get('trip') ?? [],
    owner,
    project,
    removedIds: new Set(),
    searching: false
  })

  expect(view.sessions.map(session => session.id)).toEqual(['copied', 'older'])
  expect(view.count).toBe(31)
})
