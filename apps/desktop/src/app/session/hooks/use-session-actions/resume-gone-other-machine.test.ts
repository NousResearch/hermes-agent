// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as HermesModule from '@/hermes'
import { getSession } from '@/hermes'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'
import { $activeGatewayProfile, $profiles } from '@/store/profile'
import { $projectTree } from '@/store/projects'
import {
  $cronSessions,
  $messagingSessions,
  $resumeFailedSessionId,
  $sessions,
  $unlistedSessionOwnerRows
} from '@/store/session'
import type { SessionInfo } from '@/types/hermes'

import { recoverGoneResume } from './resume-gone'
import { probeStoredSession } from './utils'

vi.mock('@/hermes', async importActual => ({
  ...(await importActual<typeof HermesModule>()),
  getSession: vi.fn()
}))

const mockGetSession = vi.mocked(getSession)
const NOT_HERE = new Error('404: Session not found')

/** A window with two machines that each call their agent `default`: this device and a saved one. */
function twoMachines(): void {
  $connectionsRegistry.set({
    connections: [
      { id: 'local', kind: 'local', label: 'This device' },
      { id: 'studio', kind: 'remote', label: 'Studio' }
    ]
  } as never)
  $profiles.set([{ name: 'default' }] as never)
  $activeGatewayProfile.set('default')
}

/** The other machine has answered for its list of agents, so a miss on each of them is the whole answer. */
function studioAgentsKnown(...agents: string[]): void {
  $fleetRoster.set({
    agents: agents.map(profile => ({ connectionId: 'studio', profile })),
    sources: [{ connectionId: 'studio', kind: 'remote', label: 'Studio', reachable: true }]
  } as never)
}

function clearRows(): void {
  $fleetRoster.set(null)
  $cronSessions.set([])
  $messagingSessions.set([])
  $sessions.set([])
  $projectTree.set([])
  $unlistedSessionOwnerRows.set([])
  $resumeFailedSessionId.set(null)
}

/** The scope a lookup named: a bare agent name asks the machine the window is working on. */
const askedMachine = (scope: unknown): string =>
  scope && typeof scope === 'object' ? String((scope as { connectionId?: string }).connectionId) : 'local'

describe('a chat on the other machine, reopened with no owner on record', () => {
  beforeEach(() => {
    clearRows()
    twoMachines()
    mockGetSession.mockReset()
  })

  afterEach(() => {
    clearRows()
    $connectionsRegistry.set(null)
    $profiles.set([])
  })

  it('is not called gone when only this device was asked', async () => {
    mockGetSession.mockImplementation(async (id, scope) => {
      if (askedMachine(scope) === 'studio') {
        return { id, profile: 'default' } as SessionInfo
      }

      throw NOT_HERE
    })

    const probe = await probeStoredSession('studio-chat')

    // Found, and owned by the machine that has it: the reopen goes there, not to this device's `default`.
    expect(probe).toMatchObject({ session: { connection_id: 'studio', profile: 'default' }, status: 'found' })
    expect($sessions.get()).toMatchObject([{ connection_id: 'studio', id: 'studio-chat' }])
  })

  it('is found on an agent of the other machine that this device does not have', async () => {
    studioAgentsKnown('default', 'research')
    mockGetSession.mockImplementation(async (id, scope) => {
      if (askedMachine(scope) === 'studio' && (scope as { profile: string }).profile === 'research') {
        return { id } as SessionInfo
      }

      throw NOT_HERE
    })

    expect(await probeStoredSession('studio-chat')).toMatchObject({
      session: { connection_id: 'studio', profile: 'research' },
      status: 'found'
    })
  })

  it('stays on its route and retries: no fresh draft takes its place', async () => {
    mockGetSession.mockImplementation(async (id, scope) => {
      if (askedMachine(scope) === 'studio') {
        return { id, profile: 'default' } as SessionInfo
      }

      throw NOT_HERE
    })
    const onDraft = vi.fn()

    await recoverGoneResume({ isCurrent: () => true, onDraft, storedSessionId: 'studio-chat' })

    expect(onDraft).not.toHaveBeenCalled()
    expect($resumeFailedSessionId.get()).toBe('studio-chat')
  })

  it('is not called gone while the other machine cannot answer', async () => {
    mockGetSession.mockImplementation(async (_id, scope) => {
      throw askedMachine(scope) === 'studio' ? new Error('Could not reach the remote Hermes gateway') : NOT_HERE
    })
    const onDraft = vi.fn()

    await recoverGoneResume({ isCurrent: () => true, onDraft, storedSessionId: 'studio-chat' })

    expect(onDraft).not.toHaveBeenCalled()
  })

  it('is not called gone on the word of a machine whose agents are not all known', async () => {
    mockGetSession.mockRejectedValue(NOT_HERE)
    const onDraft = vi.fn()

    expect(await probeStoredSession('studio-chat')).toEqual({ otherMachineUnanswered: true, status: 'inconclusive' })
    await recoverGoneResume({ isCurrent: () => true, onDraft, storedSessionId: 'studio-chat' })

    expect(onDraft).not.toHaveBeenCalled()
  })

  it('is called gone once every machine says so, and the fresh draft takes its place', async () => {
    studioAgentsKnown('default')
    mockGetSession.mockRejectedValue(NOT_HERE)
    const onDraft = vi.fn()

    expect((await probeStoredSession('deleted-chat')).status).toBe('gone')
    await recoverGoneResume({ isCurrent: () => true, onDraft, storedSessionId: 'deleted-chat' })

    expect(onDraft).toHaveBeenCalledOnce()
    expect(mockGetSession).toHaveBeenCalledWith('deleted-chat', { connectionId: 'studio', profile: 'default' })
  })

  it('does not ask a machine saved for agent tools only, which has no chats', async () => {
    $connectionsRegistry.set({
      connections: [
        { id: 'local', kind: 'local', label: 'This device' },
        { agentToolsOnly: true, id: 'toolbox', kind: 'ssh', label: 'Toolbox' }
      ]
    } as never)
    mockGetSession.mockRejectedValue(NOT_HERE)

    expect((await probeStoredSession('deleted-chat')).status).toBe('gone')
    expect(mockGetSession.mock.calls.every(([, scope]) => typeof scope === 'string')).toBe(true)
  })

  it('is still called gone when this device is the only machine', async () => {
    $connectionsRegistry.set({ connections: [{ id: 'local', kind: 'local', label: 'This device' }] } as never)
    mockGetSession.mockRejectedValue(NOT_HERE)
    const onDraft = vi.fn()

    expect((await probeStoredSession('deleted-chat')).status).toBe('gone')
    await recoverGoneResume({ isCurrent: () => true, onDraft, storedSessionId: 'deleted-chat' })

    expect(onDraft).toHaveBeenCalledOnce()
  })
})
