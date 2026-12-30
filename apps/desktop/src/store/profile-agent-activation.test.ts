// @vitest-environment jsdom
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry, HermesConnection } from '@/global'

import { deferred } from '../test/deferred'

import { $connectionsRegistry } from './connection-registry-state'

// Registry-agent activation (ensureGatewayAgent — the SDK ensureAgent door).
// Two regressions pinned here:
//  1. Activating an ALREADY-OPEN registry agent must still resync
//     $connection (via getConnectionFor) and move $activeGatewayProfile —
//     previously only a freshly-dialed socket synced $connection (inside
//     openSecondary), so re-activating an open agent left REST/fs/media and
//     image-attach routing on the previous backend (same class as #46651).
//  2. Agent activations share the gatewaySwitch mutex with profile switches —
//     without it, two rapid activations could complete out of order and the
//     EARLIER setActive() landed last.

const ensureGatewayForAgent = vi.fn(async (_connectionId: null | string, _profile: string) => true)
const ensureGatewayForProfile = vi.fn(async (_profile: string) => undefined)
const openGatewayForProfile = vi.fn(async (_profile: string) => undefined)
const $gateway = atom<unknown>({ id: 'live-socket' })
const resetStarmapGraph = vi.fn()

let frontConnectionId: null | string = null

vi.mock('@/store/gateway', () => ({
  $gateway,
  activeGatewayConnectionId: () => frontConnectionId,
  // Both activation doors publish the registry route; the latest call owns it.
  activeGatewayProfileKey: () => {
    const profileOrder = ensureGatewayForProfile.mock.invocationCallOrder.at(-1) ?? 0
    const agentOrder = ensureGatewayForAgent.mock.invocationCallOrder.at(-1) ?? 0

    return agentOrder > profileOrder
      ? ensureGatewayForAgent.mock.lastCall?.[1]
      : (ensureGatewayForProfile.mock.lastCall?.[0] ?? $activeGatewayProfile.get())
  },
  ensureGatewayForAgent,
  ensureGatewayForProfile,
  openGatewayForProfile
}))
vi.mock('@/hermes', () => ({
  getProfiles: vi.fn(async () => ({ profiles: [] })),
  setApiRequestProfile: vi.fn()
}))
vi.mock('@/lib/query-client', () => ({ invalidateProfileScopedQueries: vi.fn() }))
vi.mock('@/store/starmap', () => ({ reloadOpenStarmapGraph: vi.fn(), resetStarmapGraph }))

const {
  $activeGatewayProfile,
  currentProfileSelectionRevision,
  ensureGatewayAgent,
  ensureGatewayProfile,
  resolveNewChatOwnerRoute
} = await import('./profile')

const {
  $connection,
  $currentModel,
  $currentProvider,
  setComposerSelectionOwner,
  setCurrentModel,
  setCurrentModelSource,
  setCurrentProvider
} = await import('./session')

const agentConn = (over: Partial<HermesConnection> = {}): HermesConnection =>
  ({ baseUrl: 'https://homelab.invalid', mode: 'remote', profile: 'research', ...over }) as HermesConnection

const localConn = (over: Partial<HermesConnection> = {}): HermesConnection =>
  ({ baseUrl: '', mode: 'local', profile: 'default', ...over }) as HermesConnection

const getConnection = vi.fn<(profile?: string | null) => Promise<HermesConnection>>()

const getConnectionFor =
  vi.fn<(payload: { connectionId?: null | string; profile?: null | string; wake?: boolean }) => Promise<HermesConnection>>()

beforeEach(() => {
  const localStorage = window.localStorage

  localStorage.clear()
  getConnection.mockReset()
  getConnectionFor.mockReset()
  ensureGatewayForAgent.mockClear()
  ensureGatewayForProfile.mockClear()
  frontConnectionId = null
  $gateway.set({ id: 'live-socket' })
  $activeGatewayProfile.set('default')
  $connection.set(localConn())
  vi.stubGlobal('window', { hermesDesktop: { getConnection, getConnectionFor }, localStorage })
  setComposerSelectionOwner('homelab', 'default')
})

afterEach(() => {
  vi.unstubAllGlobals()
  $connection.set(null)
})

describe('ensureGatewayAgent → $connection / $activeGatewayProfile sync', () => {
  it('resyncs $connection and $activeGatewayProfile even when the agent socket is already open', async () => {
    // The store-level activation resolves instantly (socket already open) —
    // exactly the case that used to skip the sync entirely.
    getConnectionFor.mockResolvedValue(agentConn())

    await ensureGatewayAgent('homelab', 'research')

    expect(ensureGatewayForAgent).toHaveBeenCalledWith('homelab', 'research')
    expect(getConnectionFor).toHaveBeenCalledWith({ connectionId: 'homelab', profile: 'research' })
    expect($activeGatewayProfile.get()).toBe('research')
    expect($connection.get()?.mode).toBe('remote')
    expect($connection.get()?.profile).toBe('research')
  })

  it('wakes a Cloud agent from its first lookup, which the dial joins', async () => {
    getConnectionFor.mockResolvedValue(agentConn())
    $connectionsRegistry.set({
      connections: [{ id: 'homelab', kind: 'cloud', label: 'Atlas', portalAgentId: 'agt_1' }]
    } as unknown as DesktopConnectionsRegistry)

    await ensureGatewayAgent('homelab', 'research').finally(() => $connectionsRegistry.set(null))

    expect(getConnectionFor).toHaveBeenCalledWith({ connectionId: 'homelab', profile: 'research', wake: true })
  })

  it('leaves the prior connection intact when the descriptor fetch fails', async () => {
    getConnectionFor.mockRejectedValue(new Error('source unreachable'))

    await ensureGatewayAgent('homelab', 'research')

    expect($activeGatewayProfile.get()).toBe('research')
    // Best-effort: boot/reconnect resyncs later; we must not null it out here.
    expect($connection.get()?.mode).toBe('local')
  })

  it('reseeds and persists under the activated owner when its descriptor fetch fails', async () => {
    setComposerSelectionOwner('homelab', 'default')
    setCurrentModel('grok-4')
    setCurrentProvider('xai-oauth')
    setCurrentModelSource('manual')
    getConnectionFor.mockRejectedValue(new Error('source unreachable'))

    // Mirrors ContribWiring's gateway-scope effect: the active-profile
    // publication forces the target profile's model/provider defaults.
    const unbind = $activeGatewayProfile.subscribe(profile => {
      if (profile === 'research') {
        setCurrentModel('local/model')
        setCurrentProvider('custom:local')
        setCurrentModelSource('default')
      }
    })

    await ensureGatewayAgent('homelab', 'research')
    unbind()

    expect($connection.get()?.mode).toBe('local')
    expect($currentModel.get()).toBe('local/model')
    expect($currentProvider.get()).toBe('custom:local')

    setComposerSelectionOwner('homelab', 'default')
    expect($currentModel.get()).toBe('grok-4')
    expect($currentProvider.get()).toBe('xai-oauth')

    setComposerSelectionOwner('homelab', 'research')
    expect($currentModel.get()).toBe('local/model')
    expect($currentProvider.get()).toBe('custom:local')
  })

  it('does not persist a legacy profile reseed when its owner descriptor is unresolved', async () => {
    setComposerSelectionOwner('homelab', 'default')
    setCurrentModel('grok-4')
    setCurrentProvider('xai-oauth')
    setCurrentModelSource('manual')
    getConnection.mockRejectedValue(new Error('source unreachable'))

    const unbind = $activeGatewayProfile.subscribe(profile => {
      if (profile === 'research') {
        setCurrentModel('unresolved-model')
        setCurrentProvider('unresolved-provider')
        setCurrentModelSource('default')
      }
    })

    await ensureGatewayProfile('research')
    unbind()

    setComposerSelectionOwner('homelab', 'default')
    expect($currentModel.get()).toBe('grok-4')
    expect($currentProvider.get()).toBe('xai-oauth')
    expect(
      [...Array(window.localStorage.length)].map((_, index) =>
        window.localStorage.getItem(window.localStorage.key(index) || '')
      )
    ).not.toContain('unresolved-model')
  })

  it('does not republish a registry identity invalidated during activation', async () => {
    ensureGatewayForAgent.mockResolvedValueOnce(false)

    await ensureGatewayAgent('removed-source', 'research')

    expect($activeGatewayProfile.get()).toBe('default')
    expect($connection.get()?.mode).toBe('local')
    // The descriptor lookup DOES run: it is issued concurrently with the dial
    // so nothing awaits between the activation verdict and the publication
    // frame. The invariant that matters — nothing is PUBLISHED for a dead
    // target — is asserted above; the lookup itself is a read-only probe.
    expect(getConnectionFor).toHaveBeenCalledTimes(1)
  })

  it('falls through to the profile path for a null connectionId', async () => {
    getConnection.mockResolvedValue(agentConn({ mode: 'local', profile: 'research' }))

    await ensureGatewayAgent(null, 'research')

    expect(ensureGatewayForProfile).toHaveBeenCalledWith('research')
    expect(ensureGatewayForAgent).not.toHaveBeenCalled()
    expect(getConnectionFor).not.toHaveBeenCalled()
  })

  it('keeps an explicit local registry id on the registry-aware path', async () => {
    getConnectionFor.mockResolvedValue(localConn({ profile: 'research' }))

    await ensureGatewayAgent('local', 'research')

    expect(ensureGatewayForAgent).toHaveBeenCalledWith('local', 'research')
    expect(ensureGatewayForProfile).not.toHaveBeenCalled()
    expect(getConnectionFor).toHaveBeenCalledWith({ connectionId: 'local', profile: 'research' })
  })
})

describe('ensureGatewayAgent shares the gatewaySwitch mutex with profile switches', () => {
  it('serializes an agent activation behind an in-flight profile switch', async () => {
    const profileGate = deferred()
    const order: string[] = []

    ensureGatewayForProfile.mockImplementation(async (profile: string) => {
      order.push(`profile:${profile}`)
      await profileGate.promise
    })
    ensureGatewayForAgent.mockImplementation(async (_connectionId, profile) => {
      order.push(`agent:${profile}`)

      return true
    })
    getConnection.mockResolvedValue(localConn({ profile: 'worker' }))
    getConnectionFor.mockResolvedValue(agentConn())

    // Start a profile switch that stalls mid-flight, then an agent
    // activation. The agent activation must NOT start until the profile
    // switch settles — otherwise the earlier setActive could land last.
    const profileSwitch = ensureGatewayProfile('worker')
    await Promise.resolve()
    const agentSwitch = ensureGatewayAgent('homelab', 'research')
    await Promise.resolve()

    expect(order).toEqual(['profile:worker'])

    profileGate.resolve()
    await profileSwitch
    await agentSwitch

    expect(order).toEqual(['profile:worker', 'agent:research'])
    // The LAST activation wins the active pointer.
    expect($activeGatewayProfile.get()).toBe('research')
    expect($connection.get()?.profile).toBe('research')
  })

  it('serializes every profile waiter after three overlapping activations wake together', async () => {
    const firstGate = deferred()
    const secondGate = deferred()
    const thirdGate = deferred()
    const order: string[] = []

    ensureGatewayForProfile.mockImplementation(async (profile: string) => {
      order.push(`start:${profile}`)

      if (profile === 'worker') {
        await firstGate.promise
      } else if (profile === 'research') {
        await secondGate.promise
      } else if (profile === 'writer') {
        await thirdGate.promise
      }

      order.push(`finish:${profile}`)
    })
    getConnection.mockImplementation(async profile => localConn({ profile: profile || 'default' }))

    const first = ensureGatewayProfile('worker')
    await Promise.resolve()
    const second = ensureGatewayProfile('research')
    const third = ensureGatewayProfile('writer')
    await Promise.resolve()

    expect(order).toEqual(['start:worker'])

    firstGate.resolve()
    await first
    await vi.waitFor(() => expect(order).toContain('start:research'))

    // The third activation was requested last, but it must not enter while the
    // second waiter owns the switch mutex after both woke behind `worker`.
    expect(order).not.toContain('start:writer')

    secondGate.resolve()
    await second
    await vi.waitFor(() => expect(order).toContain('start:writer'))
    thirdGate.resolve()
    await third

    expect(order).toEqual([
      'start:worker',
      'finish:worker',
      'start:research',
      'finish:research',
      'start:writer',
      'finish:writer'
    ])
    expect($activeGatewayProfile.get()).toBe('writer')
    expect($connection.get()?.profile).toBe('writer')
  })

  it('serializes a profile switch behind an in-flight agent activation', async () => {
    const agentGate = deferred()
    const order: string[] = []

    ensureGatewayForAgent.mockImplementation(async (_connectionId, profile) => {
      order.push(`agent:${profile}`)
      await agentGate.promise

      return true
    })
    ensureGatewayForProfile.mockImplementation(async (profile: string) => {
      order.push(`profile:${profile}`)
    })
    getConnection.mockResolvedValue(localConn({ profile: 'worker' }))
    getConnectionFor.mockResolvedValue(agentConn())

    const agentSwitch = ensureGatewayAgent('homelab', 'research')
    await Promise.resolve()
    const profileSwitch = ensureGatewayProfile('worker')
    await Promise.resolve()

    expect(order).toEqual(['agent:research'])

    agentGate.resolve()
    await agentSwitch
    await profileSwitch

    expect(order).toEqual(['agent:research', 'profile:worker'])
    expect($activeGatewayProfile.get()).toBe('worker')
  })
})

describe('ensureGatewayAgent commit hook (beforeActivate) — the Sessions switcher door (#93937)', () => {
  it('runs the hook inside the serialized section, right before the activation; a declined hook activates nothing', async () => {
    const profileGate = deferred()
    const order: string[] = []

    ensureGatewayForProfile.mockImplementation(async (profile: string) => {
      order.push(`profile:${profile}`)
      await profileGate.promise
    })
    ensureGatewayForAgent.mockImplementation(async (_connectionId, profile) => {
      order.push(`agent:${profile}`)

      return true
    })
    getConnection.mockResolvedValue(localConn({ profile: 'worker' }))
    getConnectionFor.mockResolvedValue(agentConn())

    const profileSwitch = ensureGatewayProfile('worker')
    await Promise.resolve()

    const declined = ensureGatewayAgent('homelab', 'research', {
      beforeActivate: () => {
        order.push('hook:declined')

        return false
      }
    })

    await Promise.resolve()
    // The hook waits for its turn — it must see the world AFTER the earlier
    // switch published, never before.
    expect(order).toEqual(['profile:worker'])

    profileGate.resolve()
    await profileSwitch
    await declined

    expect(order).toEqual(['profile:worker', 'hook:declined'])
    expect(ensureGatewayForAgent).not.toHaveBeenCalled()
    expect(getConnectionFor).not.toHaveBeenCalled()
    expect($activeGatewayProfile.get()).toBe('worker')

    // An accepted hook runs synchronously before the activation starts.
    await ensureGatewayAgent('homelab', 'research', {
      beforeActivate: () => {
        order.push('hook:accepted')

        return true
      }
    })

    expect(order).toEqual(['profile:worker', 'hook:declined', 'hook:accepted', 'agent:research'])
    expect($activeGatewayProfile.get()).toBe('research')
    expect($connection.get()?.profile).toBe('research')
  })

  it('a descriptor lookup that never answers is bounded, fails open, and releases the mutex', async () => {
    vi.useFakeTimers()

    try {
      getConnectionFor.mockImplementationOnce(() => new Promise<HermesConnection>(() => undefined))

      const activation = ensureGatewayAgent('homelab', 'research')
      await vi.advanceTimersByTimeAsync(20_000)
      await activation

      // Activated; the previous descriptor is kept (fail open), not nulled.
      expect($activeGatewayProfile.get()).toBe('research')
      expect($connection.get()?.mode).toBe('local')

      // The next switch is not stuck behind the stalled lookup.
      getConnectionFor.mockResolvedValue(agentConn({ profile: 'writer' }))
      await ensureGatewayAgent('homelab', 'writer')

      expect($activeGatewayProfile.get()).toBe('writer')
      expect($connection.get()?.profile).toBe('writer')
    } finally {
      vi.useRealTimers()
    }
  })

  it('an aborted activation releases the mutex and cannot publish when its work settles later', async () => {
    const activationGate = deferred()
    const controller = new AbortController()

    ensureGatewayForAgent.mockImplementationOnce(async () => {
      await activationGate.promise

      return true
    })
    getConnectionFor.mockImplementation(async ({ profile }) => agentConn({ profile: profile ?? 'default' }))

    const abandoned = ensureGatewayAgent('homelab', 'research', { signal: controller.signal })
    await vi.waitFor(() => expect(ensureGatewayForAgent).toHaveBeenCalledTimes(1))

    controller.abort()

    try {
      const winner = ensureGatewayAgent('homelab', 'writer')
      await vi.waitFor(() => expect(ensureGatewayForAgent).toHaveBeenCalledTimes(2))
      await winner

      expect($activeGatewayProfile.get()).toBe('writer')
      expect($connection.get()?.profile).toBe('writer')
    } finally {
      activationGate.resolve()
      await abandoned
    }

    // The detached activation completed after cancellation but did not regain
    // ownership and overwrite the newer source/profile publication.
    expect($activeGatewayProfile.get()).toBe('writer')
    expect($connection.get()?.profile).toBe('writer')
  })

  it('advances profileSelectionRevision synchronously so boot primary adoption does not clobber a routed agent', async () => {
    const activationGate = deferred()
    ensureGatewayForAgent.mockImplementationOnce(async () => {
      await activationGate.promise

      return true
    })
    getConnectionFor.mockResolvedValueOnce(agentConn({ connectionId: 'mini', profile: 'reviewer' }))

    const revBefore = currentProfileSelectionRevision()
    const pending = ensureGatewayAgent('mini', 'reviewer')

    expect(currentProfileSelectionRevision()).toBeGreaterThan(revBefore)

    activationGate.resolve()
    await pending
  })
})

describe('opening another chat of the agent already in front', () => {
  const inFront = async () => {
    getConnectionFor.mockImplementation(async ({ connectionId, profile }) =>
      agentConn({ connectionId: connectionId ?? undefined, profile: profile ?? undefined })
    )
    $gateway.set({ connectionState: 'open', id: 'live-socket' })
    await ensureGatewayAgent('homelab', 'research')
    frontConnectionId = 'homelab'
    getConnectionFor.mockClear()
    ensureGatewayForAgent.mockClear()
  }

  it('activates nothing and publishes nothing, so no mounted chat redraws', async () => {
    await inFront()
    const published = vi.fn()
    const stop = $connection.listen(published)

    await ensureGatewayAgent('homelab', 'research')
    stop()

    expect(published).not.toHaveBeenCalled()
    expect(ensureGatewayForAgent).not.toHaveBeenCalled()
    expect(getConnectionFor).not.toHaveBeenCalled()
  })

  it.each<[string, () => void, string, string]>([
    ['another agent on the machine', () => {}, 'homelab', 'writer'],
    ['the same name on another machine', () => {}, 'office', 'research'],
    ['a dropped socket', () => $gateway.set({ connectionState: 'closed', id: 'live-socket' }), 'homelab', 'research'],
    ['a route that moved underneath', () => (frontConnectionId = 'office'), 'homelab', 'research'],
    ['a descriptor of another machine', () => $connection.set(agentConn({ connectionId: 'office' })), 'homelab', 'research'],
    ['a profile pointer left behind', () => $activeGatewayProfile.set('writer'), 'homelab', 'research']
  ])('still activates for %s', async (_case, change, connectionId, profile) => {
    await inFront()
    change()

    await ensureGatewayAgent(connectionId, profile)

    expect(ensureGatewayForAgent).toHaveBeenCalledWith(connectionId, profile)
    expect($connection.get()?.connectionId).toBe(connectionId)
  })

  it('still runs a commit hook inside its own activation', async () => {
    await inFront()
    const beforeActivate = vi.fn(() => true)

    await ensureGatewayAgent('homelab', 'research', { beforeActivate })

    expect(beforeActivate).toHaveBeenCalledOnce()
    expect(ensureGatewayForAgent).toHaveBeenCalledOnce()
  })
})

describe('a new chat nobody picked an agent for, while a clicked chat is still switching (#170832)', () => {
  it('belongs to the agent the window is moving to, and to the old one again if the switch fails', async () => {
    frontConnectionId = 'local'
    $activeGatewayProfile.set('default')
    const gate = deferred<boolean>()
    ensureGatewayForAgent.mockImplementationOnce(() => gate.promise)

    const switching = ensureGatewayAgent('homelab', 'research')
    await vi.waitFor(() => expect(ensureGatewayForAgent).toHaveBeenCalled())
    expect(resolveNewChatOwnerRoute()).toEqual({ connectionId: 'homelab', profile: 'research' })

    gate.reject(new Error('host is down'))
    await expect(switching).rejects.toThrow('host is down')
    expect(resolveNewChatOwnerRoute()).toEqual({ connectionId: 'local', profile: 'default' })
  })
})
