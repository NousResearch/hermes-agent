// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { TooltipProvider } from '@/components/ui/tooltip'
import type { SessionInfo } from '@/hermes'
import type * as GatewayStore from '@/store/gateway'
import {
  $portalAgentProjects,
  $portalProjectExpanded,
  $portalProjectSessions,
  agentPortalProjectsFor,
  createPortalProject,
  mergeBackendPortalProjects,
  mergePortalProjectView,
  portalProjectCacheKey
} from '@/store/portal-projects'
import { syncPortalAgentProjects } from '@/store/portal-projects-sync'

import type { SimplifiedAgent } from '../use-simplified-agents'

import { PortalAgentProjects } from './portal-agent-projects'

const requestGatewayForAgent = vi.fn()

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<typeof GatewayStore>()),
  activeGatewayConnectionId: () => 'ham',
  requestGatewayForAgent: (...args: unknown[]) => requestGatewayForAgent(...args)
}))

const remoteOwner = { connectionId: 'ham', profile: 'default' }

const remoteAgent = {
  connectionId: 'ham',
  gateway: 'ham.sdhost.cc',
  id: '["ham","default"]',
  isPrimary: false,
  label: 'Hermes',
  profile: 'default'
} as unknown as SimplifiedAgent

function renderProjectList(opts: {
  owner?: { connectionId: null | string; profile: string }
  agent?: SimplifiedAgent
  onResume?: (id: string, row: SessionInfo) => void
  gatewayOpen?: boolean
}) {
  const owner = opts.owner ?? remoteOwner
  const entry = agentPortalProjectsFor($portalAgentProjects.get(), owner)
  const cache = $portalProjectSessions.get()
  const sessionsByProject = new Map<string, SessionInfo[]>()
  const projectCounts = new Map<string, number>()
  const projectHydrated = new Map<string, boolean>()
  const projectLoading = new Map<string, boolean>()
  const projectFailed = new Map<string, boolean>()

  for (const project of entry.projects) {
    const view = mergePortalProjectView({
      agentProjects: entry,
      allAgentSessionsById: new Map(),
      archivedIds: new Set(),
      backendEntry: cache[portalProjectCacheKey(owner, project.id)],
      isPinned: () => false,
      loadedProjectSessions: [],
      project,
      removedIds: new Set(),
      searching: false
    })

    sessionsByProject.set(project.id, view.sessions)
    projectCounts.set(project.id, view.count)
    projectHydrated.set(project.id, view.hydrated)
    projectLoading.set(project.id, view.loading)
    projectFailed.set(project.id, view.failed)
  }

  return render(
    <TooltipProvider>
      <PortalAgentProjects
        agent={opts.agent ?? remoteAgent}
        allAgentSessionIds={[]}
        gatewayOpen={opts.gatewayOpen ?? true}
        owner={owner}
        projectCounts={projectCounts}
        projectFailed={projectFailed}
        projectHydrated={projectHydrated}
        projectLoading={projectLoading}
        projects={entry.projects}
        renderChats={chats => (
          <div>
            {chats.map(chat => (
              <button key={chat.id} onClick={() => opts.onResume?.(chat.id, chat)} type="button">
                {chat.title}
              </button>
            ))}
          </div>
        )}
        searching={false}
        sessionsByProject={sessionsByProject}
      />
    </TooltipProvider>
  )
}

beforeEach(() => {
  window.localStorage.clear()
  $portalAgentProjects.set({})
  $portalProjectExpanded.set({})
  $portalProjectSessions.set({})
  requestGatewayForAgent.mockReset()
})

afterEach(() => {
  cleanup()
})

describe('PortalAgentProjects (HADESK-230)', () => {
  it('shows real backend count before expand, shows loading while fetching, then lists older sessions with owner tags', async () => {
    let resolveSessions!: (value: unknown) => void

    const pendingSessions = new Promise(resolve => {
      resolveSessions = resolve
    })

    requestGatewayForAgent.mockImplementation((_conn, _profile, method) => {
      if (method === 'projects.list') {
        return Promise.resolve({
          projects: [
            {
              created_at: 100,
              folders: [{ is_primary: true, path: '/srv/mercury' }],
              id: 'p_mercury',
              name: 'mercury-relay-plugin',
              primary_path: '/srv/mercury'
            }
          ]
        })
      }

      if (method === 'projects.tree') {
        return Promise.resolve({
          projects: [
            {
              id: 'p_mercury',
              isAuto: false,
              isNoProject: false,
              label: 'mercury-relay-plugin',
              path: '/srv/mercury',
              repos: [],
              sessionCount: 5,
              sessionIds: ['old-1', 'old-2', 'old-3', 'old-4', 'old-5']
            }
          ]
        })
      }

      if (method === 'projects.project_sessions') {
        return pendingSessions
      }

      return Promise.resolve({})
    })

    await syncPortalAgentProjects(remoteOwner)

    const onResume = vi.fn()
    const first = renderProjectList({ onResume })

    // Badge shows 5 right after sync with 0 sessions loaded on page 1.
    const row = screen.getByRole('button', { name: /^mercury-relay-plugin/i })
    expect(row.querySelector('.portal-project-count')?.textContent).toBe('5')

    // Click to expand: triggers projects.project_sessions and shows loading instead of empty "+ New chat".
    fireEvent.click(row)
    first.unmount()

    const whileLoading = renderProjectList({ onResume })
    await waitFor(() => {
      expect(requestGatewayForAgent).toHaveBeenCalledWith(
        'ham',
        'default',
        'projects.project_sessions',
        { profile: 'default', project_id: 'p_mercury' },
        15_000
      )
    })
    whileLoading.unmount()

    const loadingRender = renderProjectList({ onResume })
    expect(screen.getByText('Loading…')).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'New chat' })).toBeNull()

    resolveSessions({
      project: {
        id: 'p_mercury',
        label: 'mercury-relay-plugin',
        path: '/srv/mercury',
        repos: [
          {
            groups: [
              {
                id: 'lane-1',
                label: 'main',
                path: '/srv/mercury',
                sessions: [
                  { id: 'old-1', last_active: 50, started_at: 50, title: 'Mercury chat 1' },
                  { id: 'old-2', last_active: 40, started_at: 40, title: 'Mercury chat 2' },
                  { id: 'old-3', last_active: 30, started_at: 30, title: 'Mercury chat 3' },
                  { id: 'old-4', last_active: 20, started_at: 20, title: 'Mercury chat 4' },
                  { id: 'old-5', last_active: 10, started_at: 10, title: 'Mercury chat 5' }
                ]
              }
            ],
            id: '/srv/mercury',
            label: 'mercury',
            path: '/srv/mercury',
            sessionCount: 5
          }
        ],
        sessionCount: 5,
        sessionIds: ['old-1', 'old-2', 'old-3', 'old-4', 'old-5']
      }
    })

    await waitFor(() => {
      expect($portalProjectSessions.get()[portalProjectCacheKey(remoteOwner, 'p_mercury')]?.sessions).toHaveLength(5)
    })

    loadingRender.unmount()
    renderProjectList({ onResume })

    expect(screen.getByRole('button', { name: 'Mercury chat 1' })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Mercury chat 5' })).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Mercury chat 3' }))
    expect(onResume).toHaveBeenCalledWith(
      'old-3',
      expect.objectContaining({ connection_id: 'ham', id: 'old-3', profile: 'default' })
    )
  })

  it('does not issue RPCs for local-only projects when expanded', () => {
    const localOwner = { connectionId: null, profile: 'default' }
    const created = createPortalProject(localOwner, 'Local scratch')!
    $portalProjectExpanded.set({ [created.project.id]: true })

    renderProjectList({
      agent: { ...remoteAgent, connectionId: null },
      owner: localOwner
    })

    expect(requestGatewayForAgent).not.toHaveBeenCalled()
    expect(screen.getByRole('button', { name: 'New chat' })).toBeTruthy()
  })

  it('fetches immediately when a backend project is already expanded at boot', async () => {
    mergeBackendPortalProjects(remoteOwner, [
      {
        created_at: 100,
        folders: [{ is_primary: true, path: '/srv/cutover' }],
        id: 'p_cutover',
        name: 'hermes-gateway-cutover',
        primary_path: '/srv/cutover'
      }
    ])
    $portalProjectExpanded.set({ p_cutover: true })
    requestGatewayForAgent.mockResolvedValueOnce({ project: null })

    renderProjectList({})

    await waitFor(() => {
      expect(requestGatewayForAgent).toHaveBeenCalledWith(
        'ham',
        'default',
        'projects.project_sessions',
        { profile: 'default', project_id: 'p_cutover' },
        15_000
      )
    })
  })
})
