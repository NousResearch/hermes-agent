// @vitest-environment jsdom
import { atom, type ReadableAtom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'

// On a local multiplex install every agent rides the one host backend's primary
// socket. Opening an agent's chat activates that socket for the agent; what the
// window publishes in that step is what every profile-scoped surface (locale
// reload, status, config, sidebar) reacts to, so it must name the agent with
// its own descriptor — never the primary's profile on the way to the agent.

vi.mock('@/hermes', () => ({
  setApiRequestConnection: vi.fn(),
  HermesGateway: class {
    connectionState = 'closed'
    connect = vi.fn()
    close = vi.fn()
    onEvent = vi.fn(() => () => {})
    onState = vi.fn(() => () => {})
  }
}))
vi.mock('@/store/session', () => ({
  setComposerSelectionOwner: vi.fn(),
  setConnection: vi.fn(),
  setGatewayState: vi.fn()
}))
vi.mock('@/store/notify-baseline', () => ({ markNativeNotifyBaseline: vi.fn() }))

const {
  closeSecondaryGateways,
  configureGatewayRegistry,
  ensureGatewayForAgent,
  ensureGatewayForProfile,
  setPrimaryGateway,
  setPrimaryGatewayConnectionId
} = await import('./gateway')

const descriptor = (profile: string): HermesConnection =>
  ({ connectionId: 'local', mode: 'local', profile, registryScoped: true, sharedPrimary: true }) as HermesConnection

const $profile = atom('alpha')
const $connection = atom<HermesConnection | null>(descriptor('alpha'))
let seen: string[] = []
let stop = (): void => {}

const watchPair = (stores: ReadableAtom<unknown>[]) => {
  const record = () => seen.push(`${$connection.get()?.profile}/${$profile.get()}`)
  const offs = stores.map(store => store.listen(record))

  return () => offs.forEach(off => off())
}

beforeEach(() => {
  seen = []
  $profile.set('alpha')
  $connection.set(descriptor('alpha'))
  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {
    getConnection: vi.fn(async (profile: string) => descriptor(profile)),
    getConnectionFor: vi.fn(async ({ profile }: { profile: string }) => descriptor(profile))
  }
  configureGatewayRegistry({
    onActiveConnectionChanged: connection => $connection.set(connection),
    onActiveRouteChanged: profile => $profile.set(profile),
    onEvent: vi.fn(),
    primaryConnection: () => descriptor('default')
  })
  setPrimaryGateway({ connectionState: 'open', request: vi.fn(async () => ({})) } as never, 'default')
  setPrimaryGatewayConnectionId('local', 'local')
  stop = watchPair([$profile, $connection])
})

afterEach(() => {
  stop()
  closeSecondaryGateways()
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

describe('activating an agent that rides the shared primary socket', () => {
  it('publishes the agent and its own descriptor together, never the primary profile', async () => {
    await expect(ensureGatewayForAgent('local', 'beta')).resolves.toBe(true)

    expect(seen).toEqual(['beta/beta'])
  })

  it('the profile door (a chat with no registry connection) does the same', async () => {
    await ensureGatewayForProfile('beta')

    expect(seen).toEqual(['beta/beta'])
  })
})

// The published descriptor is what Electron records for New Window: coming
// back to the primary must hand it the primary's own descriptor again.
describe('returning to the primary after a shared-primary agent was shown', () => {
  it.each([
    ['profile door', (profile: string) => ensureGatewayForProfile(profile)],
    ['agent door', (profile: string) => ensureGatewayForAgent('local', profile)]
  ])('the %s republishes the primary descriptor, once', async (_door, open) => {
    await open('beta')
    await open('default')

    expect(seen).toEqual(['beta/beta', 'default/default'])

    await open('default')

    expect(seen).toEqual(['beta/beta', 'default/default'])
  })
})

// A remote route probe that fails still rides the primary (#96493) but resolves
// no descriptor. The window must not keep the previous agent's descriptor
// published: Electron would record it, and New Window would open that agent.
describe('riding the shared primary without a resolved descriptor', () => {
  it('republishes the primary descriptor instead of keeping the last agent', async () => {
    setPrimaryGatewayConnectionId('remote-1', 'remote')
    const remote = (profile: string) =>
      ({
        ...descriptor(profile),
        connectionId: 'remote-1',
        mode: 'remote',
        sharedPrimary: false,
        sharedRemote: true
      }) as HermesConnection
    const getConnectionFor = vi.fn(async ({ profile }: { profile: string }) => {
      if (profile === 'gamma') {
        throw new Error('probe failed')
      }

      return remote(profile)
    })
    ;(window as unknown as { hermesDesktop: { getConnectionFor: unknown } }).hermesDesktop.getConnectionFor =
      getConnectionFor

    await expect(ensureGatewayForAgent('remote-1', 'beta')).resolves.toBe(true)
    await expect(ensureGatewayForAgent('remote-1', 'gamma')).resolves.toBe(true)

    expect($connection.get()?.profile).toBe('default')
    expect($profile.get()).toBe('gamma')
  })
})
