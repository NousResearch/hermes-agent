// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type * as GatewayModule from '@/store/gateway'
import type * as ProfileModule from '@/store/profile'
import { $showAllProfiles } from '@/store/profile'
import { $connection } from '@/store/session'

// An ownerless resume (no captured route, no `connection_id` on the row, no
// remembered hint) used to fall through to the BARE profile door. That door
// resolves the name against the primary route, and `default` is the primary
// profile of every source, so a resume that ran while a registry connection was
// in front re-homed the window onto this machine's local gateway: the pick that
// put it there was undone and the sidebar followed it back to the local
// profile's sessions. These tests pin the rule the other resume paths already
// follow — an ownerless row stays on the source the window is looking at.

const deps = vi.hoisted(() => ({
  activeConnectionId: null as null | string,
  ensureGatewayAgent: vi.fn(async () => undefined),
  ensureGatewayProfile: vi.fn(async () => undefined),
  onPrimary: true,
  openGatewayForAgent: vi.fn(async () => undefined),
  openGatewayForProfile: vi.fn(async () => undefined),
  requestGatewayForAgent: vi.fn(async () => undefined),
  requestGatewayForProfile: vi.fn(async () => undefined)
}))

vi.mock('@/store/gateway', async importActual => ({
  ...(await importActual<typeof GatewayModule>()),
  activeGatewayConnectionId: () => deps.activeConnectionId,
  isActivePrimary: () => deps.onPrimary,
  openGatewayForAgent: deps.openGatewayForAgent,
  openGatewayForProfile: deps.openGatewayForProfile,
  requestGatewayForAgent: deps.requestGatewayForAgent,
  requestGatewayForProfile: deps.requestGatewayForProfile
}))

vi.mock('@/store/profile', async importActual => ({
  ...(await importActual<typeof ProfileModule>()),
  ensureGatewayAgent: deps.ensureGatewayAgent,
  ensureGatewayProfile: deps.ensureGatewayProfile
}))

const { ambientResumeConnectionId, openResumeGateway, resolveResumeOwner } = await import('./resume-owner')
const { requestForSessionProfile } = await import('@/store/session-request-router')

beforeEach(() => {
  deps.activeConnectionId = null
  deps.onPrimary = true
  $showAllProfiles.set(false)
  $connection.set(null)
  vi.clearAllMocks()
})

describe('openResumeGateway keeps an ownerless resume on the visible source', () => {
  it('stays on the registry connection in front instead of the bare profile door', async () => {
    deps.activeConnectionId = 'nailde'

    await openResumeGateway('', undefined, 'default')

    expect(deps.ensureGatewayAgent).toHaveBeenCalledWith('nailde', 'default')
    expect(deps.ensureGatewayProfile).not.toHaveBeenCalled()
  })

  it('keeps the row profile when the ownerless resume names another one', async () => {
    deps.activeConnectionId = 'nailde'

    await openResumeGateway('', { connectionId: '', profile: 'orchestrator' }, undefined)

    expect(deps.ensureGatewayAgent).toHaveBeenCalledWith('nailde', 'orchestrator')
    expect(deps.ensureGatewayProfile).not.toHaveBeenCalled()
  })

  it('keeps the local profile door for the local source', async () => {
    deps.activeConnectionId = 'local'

    await openResumeGateway('', undefined, 'default')

    expect(deps.ensureGatewayProfile).toHaveBeenCalledWith('default')
    expect(deps.ensureGatewayAgent).not.toHaveBeenCalled()
  })

  // A row pinned on another gateway (#149006's surface) surfaces a profile this
  // machine has no home for, while the window sits on This device. The row alone
  // cannot name its owner, so the resume must not invent one: it keeps the local
  // profile door and fails there loudly. Resolving the owning connection needs
  // the roster — that is the row-attribution half (#160441, #153599).
  it('does not invent a gateway for a profile this machine does not serve', async () => {
    deps.activeConnectionId = 'local'

    await openResumeGateway('', undefined, 'cybersecurity_master')

    expect(deps.ensureGatewayProfile).toHaveBeenCalledWith('cybersecurity_master')
    expect(deps.ensureGatewayAgent).not.toHaveBeenCalled()
  })

  it('keeps the local profile door while no source is published', async () => {
    await openResumeGateway('', undefined, 'research')

    expect(deps.ensureGatewayProfile).toHaveBeenCalledWith('research')
    expect(deps.ensureGatewayAgent).not.toHaveBeenCalled()
  })

  it('still honours a resolved owner over the visible source', async () => {
    deps.activeConnectionId = 'nailde'

    await openResumeGateway('homelab', undefined, 'default')

    expect(deps.ensureGatewayAgent).toHaveBeenCalledWith('homelab', 'default')
    expect(deps.ensureGatewayProfile).not.toHaveBeenCalled()
  })
})

// The whole resume decision, from what the window knows to the door it dials. The connection in
// front and the window's own descriptor are published separately, and a failed descriptor lookup
// keeps the previous one, so the two can disagree.
describe('an ownerless resume while the window descriptor lags the connection in front', () => {
  const resume = async () => {
    const ambient = ambientResumeConnectionId()

    const { resolvedConnectionId, sessionOwner } = resolveResumeOwner(
      undefined,
      { id: 's', profile: 'default' } as never,
      ambient
    )

    await openResumeGateway(resolvedConnectionId, undefined, 'default')

    return sessionOwner
  }

  it('stays on the connection in front when the descriptor still names this device', async () => {
    deps.activeConnectionId = 'nailde'
    deps.onPrimary = false
    $connection.set({ baseUrl: 'http://127.0.0.1', mode: 'local' } as never)

    // The owner names that connection too. A bare `default` would send the chat's own requests
    // through this window's primary socket: dialed there, asked for here, "session not found".
    const owner = await resume()

    expect(owner).toEqual({ connectionId: 'nailde', profile: 'default' })
    expect(deps.ensureGatewayAgent).toHaveBeenCalledWith('nailde', 'default')
    expect(deps.ensureGatewayProfile).not.toHaveBeenCalled()

    await requestForSessionProfile(owner, vi.fn(), 'session.resume', { session_id: 's' })

    expect(deps.requestGatewayForAgent).toHaveBeenCalledWith('nailde', 'default', 'session.resume', expect.anything())
    expect(deps.requestGatewayForProfile).not.toHaveBeenCalled()
  })

  it("keeps the bare profile door while this window's own socket is in front", async () => {
    // A primary that is itself a saved machine answers the bare name on its own socket.
    deps.activeConnectionId = 'nailde'
    deps.onPrimary = true
    $connection.set({ baseUrl: 'http://127.0.0.1', mode: 'local' } as never)

    expect(ambientResumeConnectionId()).toBe('')
  })

  it('keeps the bare profile door for a profile socket that belongs to no saved machine', async () => {
    deps.activeConnectionId = null
    deps.onPrimary = false
    $connection.set({ baseUrl: 'http://127.0.0.1', mode: 'local' } as never)

    expect(await resume()).toBe('default')
    expect(deps.ensureGatewayProfile).toHaveBeenCalledWith('default')
  })

  it('takes the descriptor when it already names the connection in front', async () => {
    deps.activeConnectionId = 'nailde'
    deps.onPrimary = false
    $connection.set({ baseUrl: 'http://nailde', connectionId: 'nailde', mode: 'remote' } as never)

    await resume()

    expect(deps.ensureGatewayAgent).toHaveBeenCalledWith('nailde', 'default')
    expect(deps.ensureGatewayProfile).not.toHaveBeenCalled()
  })
})
