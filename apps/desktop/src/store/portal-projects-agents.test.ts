// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { agentsOnMachine, backendProfileOf } from '@/app/chat/sidebar/portal/portal-share-agents'
import type { SimplifiedAgent } from '@/app/chat/sidebar/use-simplified-agents'
import type * as GatewayStore from '@/store/gateway'
import {
  $portalAgentProjects,
  agentPortalProjectsFor,
  mergeBackendPortalProjects,
  type PortalProject
} from '@/store/portal-projects'
import { removePortalProjectAgentSynced, setPortalProjectAgentsSynced } from '@/store/portal-projects-sync'

const requestGatewayForAgent = vi.fn()

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<typeof GatewayStore>()),
  activeGatewayConnectionId: () => 'ham',
  requestGatewayForAgent: (...args: unknown[]) => requestGatewayForAgent(...args)
}))

const owner = { connectionId: 'ham', profile: 'default' }

function project(agents: string[]): PortalProject {
  return { agents, backend: true, createdAt: 1, id: 'p_shared', name: 'Shared', path: '/srv/shared' }
}

beforeEach(() => {
  window.localStorage.clear()
  $portalAgentProjects.set({})
  requestGatewayForAgent.mockReset()
})

describe('setPortalProjectAgentsSynced', () => {
  it('patches every affected agent and calls projects.set_agents', async () => {
    mergeBackendPortalProjects(owner, [
      { agents: ['default'], created_at: 1, id: 'p_shared', name: 'Shared', primary_path: '/srv/shared' }
    ])
    requestGatewayForAgent.mockImplementation((_connection, _profile, method) =>
      method === 'projects.set_agents'
        ? Promise.resolve({ project: { agents: ['default', 'ops'], id: 'p_shared' } })
        : Promise.resolve({
            projects: [
              { agents: ['default', 'ops'], created_at: 1, id: 'p_shared', name: 'Shared', primary_path: '/srv/shared' }
            ]
          })
    )

    setPortalProjectAgentsSynced(owner, project(['default']), ['default', 'ops'])

    expect(
      agentPortalProjectsFor($portalAgentProjects.get(), owner).projects.find(row => row.id === 'p_shared')?.agents
    ).toEqual(['default', 'ops'])
    expect(requestGatewayForAgent).toHaveBeenCalledWith(
      'ham',
      'default',
      'projects.set_agents',
      { agents: ['default', 'ops'], id: 'p_shared', profile: 'default' },
      expect.anything(),
      undefined,
      { spawnPriority: 'foreground' }
    )
  })

  it('removes this agent locally and refreshes the agents it was shared with', async () => {
    mergeBackendPortalProjects(owner, [
      { agents: ['default', 'ops'], created_at: 1, id: 'p_shared', name: 'Shared', primary_path: '/srv/shared' }
    ])
    requestGatewayForAgent.mockImplementation((_connection, _profile, method) =>
      method === 'projects.set_agents'
        ? Promise.resolve({ project: { agents: ['ops'], id: 'p_shared' } })
        : Promise.resolve({ projects: [] })
    )

    expect(removePortalProjectAgentSynced(owner, project(['default', 'ops']))).toBe(true)
    expect(
      agentPortalProjectsFor($portalAgentProjects.get(), owner).projects.find(row => row.id === 'p_shared')
    ).toBeUndefined()
    expect(removePortalProjectAgentSynced(owner, project(['default']))).toBe(false)

    await vi.waitFor(() =>
      expect(requestGatewayForAgent).toHaveBeenCalledWith(
        'ham',
        'ops',
        'projects.list',
        { profile: 'ops' },
        expect.anything()
      )
    )
  })
})

describe('agentsOnMachine', () => {
  it('dedupes rows by the backend target profile', () => {
    const agents = [
      { connectionId: 'box', id: 'a', label: 'Alias', profile: 'alias', targetProfile: 'work' },
      { connectionId: 'box', id: 'b', label: 'Work', profile: 'work', targetProfile: 'work' },
      { connectionId: 'other', id: 'c', label: 'Other', profile: 'work' }
    ] as unknown as SimplifiedAgent[]

    expect(agentsOnMachine(agents, 'box').map(backendProfileOf)).toEqual(['work'])
  })
})
