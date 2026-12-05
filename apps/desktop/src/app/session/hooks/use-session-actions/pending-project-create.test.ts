// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type * as GatewayStore from '@/store/gateway'

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<typeof GatewayStore>()),
  activeGatewayConnectionId: () => null,
  requestGatewayForAgent: vi.fn().mockResolvedValue({ projects: [] })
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

import { preparePendingProjectForCreate, settlePendingProjectAfterCreate } from './pending-project-create'

const owner = { connectionId: null, profile: 'default' }

beforeEach(() => {
  window.localStorage.clear()
  $pendingPortalProjectForNewChat.set(null)
  $portalAgentProjects.set({})
  $portalProjectBackendSupport.set({})
  recordPortalBackendProjectSupport(owner, true)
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
