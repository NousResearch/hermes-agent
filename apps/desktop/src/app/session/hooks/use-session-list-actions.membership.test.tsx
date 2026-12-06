// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type * as SessionsApi from '@/api/sessions'
import type { SessionInfo, SidebarSessionsResponse } from '@/hermes'
import type * as GatewayStore from '@/store/gateway'
import { recordPortalBackendProjectSupport } from '@/store/portal-projects'
import { persistPortalSessionMembership } from '@/store/portal-projects-sync'
import type * as ProjectsStore from '@/store/projects'
import { $sessions, setSessions } from '@/store/session'

import { deferred } from '../../../test/deferred'

import { useSessionListActions } from './use-session-list-actions'

const listSidebarSessions = vi.fn()
const setSessionProjectMembershipRemote = vi.fn()

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getCronJobs: async () => [],
  listSidebarSessions: (...args: unknown[]) => listSidebarSessions(...args)
}))
vi.mock('@/api/sessions', async importOriginal => ({
  ...(await importOriginal<typeof SessionsApi>()),
  setSessionProjectMembershipRemote: (...args: unknown[]) => setSessionProjectMembershipRemote(...args)
}))
vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<typeof GatewayStore>()),
  activeGatewayConnectionId: () => null,
  requestGatewayForAgent: async () => ({ projects: [] })
}))
vi.mock('@/store/projects', async importOriginal => ({
  ...(await importOriginal<typeof ProjectsStore>()),
  refreshProjects: vi.fn().mockResolvedValue(undefined),
  refreshProjectTree: vi.fn().mockResolvedValue(undefined)
}))

const owner = { connectionId: null, profile: 'default' }

const chat = (projectId: string): SessionInfo =>
  ({
    id: 's-1',
    last_active: 1000,
    message_count: 3,
    profile: 'default',
    project_id: projectId,
    source: 'desktop',
    started_at: 900,
    title: 'Chat'
  }) as SessionInfo

const page = (sessions: SessionInfo[]): SidebarSessionsResponse => ({
  cron: { sessions: [] },
  messaging: { sessions: [] },
  recents: { sessions }
})

const storedProject = () => $sessions.get().find(row => row.id === 's-1')?.project_id

beforeEach(() => {
  window.localStorage.clear()
  listSidebarSessions.mockReset()
  setSessionProjectMembershipRemote.mockReset()
  recordPortalBackendProjectSupport(owner, true)
  setSessions([chat('p_a')])
})

describe('a sidebar page read before a project move', () => {
  it('does not put the chat back in its old project, and a page read after the move still wins', async () => {
    const stale = deferred<SidebarSessionsResponse>()
    listSidebarSessions.mockReturnValueOnce(stale.promise)
    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

    // The page is requested while the chat is still in p_a...
    const refresh = result.current.refreshSessions()

    // ...the move to p_b lands...
    setSessionProjectMembershipRemote.mockResolvedValueOnce({ ok: true, project_id: 'p_b', revision: 2 })
    expect(await persistPortalSessionMembership(owner, 's-1', { project_id: 'p_b', state: 'assigned' })).toBe(true)
    expect(storedProject()).toBe('p_b')

    // ...and then the page that read p_a is applied.
    await act(async () => {
      stale.resolve(page([chat('p_a')]))
      await refresh
    })

    expect(storedProject()).toBe('p_b')

    // A page read after the move is the truth again (the chat moved on another device).
    listSidebarSessions.mockResolvedValueOnce(page([chat('p_c')]))
    await act(async () => {
      await result.current.refreshSessions()
    })

    expect(storedProject()).toBe('p_c')
  })
})
