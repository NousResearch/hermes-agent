// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type * as GatewayStore from '@/store/gateway'

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<typeof GatewayStore>()),
  activeGatewayConnectionId: () => null,
  requestGatewayForAgent: vi.fn().mockResolvedValue({ projects: [] })
}))

vi.mock('./session-create-request', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  desktopSessionCreateParams: vi.fn()
}))

import {
  $pendingPortalProjectForNewChat,
  $portalAgentProjects,
  $portalProjectBackendSupport,
  agentPortalProjectsFor,
  armPortalProjectNewChat,
  createPortalProject,
  markPendingPortalProjectLeftArmed,
  recordPortalBackendProjectSupport
} from '@/store/portal-projects'

import {
  buildNewSessionTileCreate,
  createNewSessionTile,
  preparePendingProjectForCreate,
  settlePendingProjectAfterCreate
} from './pending-project-create'
import { desktopSessionCreateParams } from './session-create-request'

const owner = { connectionId: null, profile: 'default' }

beforeEach(() => {
  window.localStorage.clear()
  $pendingPortalProjectForNewChat.set(null)
  $portalAgentProjects.set({})
  $portalProjectBackendSupport.set({})
  recordPortalBackendProjectSupport(owner, true)
})

describe('tab create project cleanup', () => {
  const armProject = () => {
    const project = createPortalProject(owner, 'A')!.project
    armPortalProjectNewChat(owner, project.id, [], null, { backend: true })

    return preparePendingProjectForCreate(null, 'default')
  }

  it('disarms the armed project when the tab create fails', async () => {
    const prepared = armProject()
    const requestGateway = vi.fn(async () => {
      throw new Error('create failed')
    })

    await expect(createNewSessionTile(null, {}, requestGateway, prepared)).rejects.toThrow('create failed')
    expect($pendingPortalProjectForNewChat.get()).toBeNull()
  })

  it('disarms the armed project when building the tab’s create params fails', async () => {
    armProject()
    vi.mocked(desktopSessionCreateParams).mockRejectedValueOnce(new Error('params failed'))

    await expect(
      buildNewSessionTileCreate('', null, 'default', { claimPendingProject: true }, null, 'sessions')
    ).rejects.toThrow('params failed')
    expect($pendingPortalProjectForNewChat.get()).toBeNull()
  })

  it('disarms the armed project when the tab create returns no stored session', async () => {
    const prepared = armProject()
    const requestGateway = vi.fn(async () => ({ session_id: 'runtime-only' }))

    await createNewSessionTile(null, {}, requestGateway as never, prepared)

    expect($pendingPortalProjectForNewChat.get()).toBeNull()
  })
})

describe('settling a chat created from a project new chat', () => {
  it.each([
    ['sent with its project id', true],
    ['filed locally once it lands', false]
  ])('leaves a later project new chat armed when an earlier one lands (%s)', (_label, backend) => {
    const projectA = createPortalProject(owner, 'A')!.project
    armPortalProjectNewChat(owner, projectA.id, [], null, { backend })
    const sentFromA = preparePendingProjectForCreate(null, 'default')
    // "New chat" in project B while A's session.create is still in flight.
    armPortalProjectNewChat(owner, 'p_b', [], null, { backend })

    settlePendingProjectAfterCreate(sentFromA, 'session-a')

    expect($pendingPortalProjectForNewChat.get()?.projectId).toBe('p_b')
    expect(agentPortalProjectsFor($portalAgentProjects.get(), owner).sessionProject['session-a']).toBe(
      backend ? undefined : projectA.id
    )
  })

  it('ends its own project new chat after the draft left the chat it was armed on', () => {
    armPortalProjectNewChat(owner, 'p_a', ['existing-1'], 'existing-1')
    const sentFromA = preparePendingProjectForCreate(null, 'default')
    markPendingPortalProjectLeftArmed()

    settlePendingProjectAfterCreate(sentFromA, 'session-a')

    expect($pendingPortalProjectForNewChat.get()).toBeNull()
  })
})
