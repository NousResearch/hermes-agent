// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { startWorkspaceSession } from '@/app/session/workspace-session-target'
import type { DesktopConnectionsRegistry, HermesConnection } from '@/global'
import type * as Hermes from '@/hermes'

import { deferred } from '../test/deferred'

vi.mock('@/app/contrib/hooks/use-background-sync', () => ({ resetLiveRuntimeTracking: vi.fn() }))
vi.mock('@/hermes', async importOriginal => {
  const actual = await importOriginal<typeof Hermes>()

  return {
    ...actual,
    getProfiles: vi.fn(async () => ({ profiles: [{ name: 'default' }] })),
    hermesApi: vi.fn(async () => ({ current: 'default', profiles: [{ name: 'default' }] })),
    HermesGateway: class {
      connectionState = 'closed'
      wsUrl = ''
      connect = async (url: string) => {
        this.wsUrl = url
        this.connectionState = 'open'
      }
      close = () => {
        this.connectionState = 'closed'
      }
      onEvent = () => () => undefined
      onState = () => () => undefined
      request = async () => ({})
    }
  }
})

import { $activeConnectionId, _resetConnectionsForTests, selectConnection, setConnectionsRegistry } from './connections'
import { $defaultProfileRoute } from './default-profile'
import {
  activeGatewayConnectionId,
  closeSecondaryGateways,
  configureGatewayRegistry,
  ensureGatewayForProfile,
  setPrimaryGateway,
  setPrimaryGatewayConnection,
  setPrimaryGatewayConnectionId
} from './gateway'
import {
  $activeGatewayProfile,
  $freshSessionRequestOptions,
  $newChatConnectionId,
  $newChatProfile,
  $newChatRoute,
  $showAllProfiles,
  ensureGatewayAgent,
  newSessionInAgent,
  resolveActiveSourceOwnerRoute,
  resolveNewChatOwnerRoute,
  selectProfile
} from './profile'
import { $gatewayState, setConnection, setGatewayState } from './session'

const registry: DesktopConnectionsRegistry = {
  version: 2,
  primary: 'homelab',
  secureTokenStorage: true,
  connections: [
    { id: 'homelab', kind: 'remote', label: 'Home', tokenSet: true, tokenPreview: null },
    { id: 'local', kind: 'local', label: 'This device', tokenSet: false, tokenPreview: null }
  ]
}

function descriptor(connectionId: string, profile = 'default'): HermesConnection {
  return {
    connectionId,
    profile,
    registryScoped: true,
    isFullscreen: false,
    nativeOverlayWidth: 0,
    logs: [],
    windowButtonPosition: null,
    mode: connectionId === 'local' ? 'local' : 'remote',
    authMode: 'token',
    token: 'test',
    wsUrl: `ws://${connectionId}.invalid/ws`,
    baseUrl: `http://${connectionId}.invalid`
  }
}

const getConnectionFor = vi.fn(async ({ connectionId, profile }: { connectionId: string; profile: string }) =>
  descriptor(connectionId, profile)
)

beforeEach(async () => {
  _resetConnectionsForTests()
  getConnectionFor.mockReset()
  getConnectionFor.mockImplementation(async ({ connectionId, profile }) => descriptor(connectionId, profile))
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: {
      getConnectionFor,
      getGatewayWsUrlFor: vi.fn(async ({ connectionId }) => ({ ok: true, wsUrl: `ws://${connectionId}.invalid/ws` })),
      api: vi.fn(async () => ({ current: 'default', profiles: [{ name: 'default' }] }))
    }
  })
  setConnectionsRegistry(registry)
  setPrimaryGateway({ connectionState: 'open', request: vi.fn(async () => ({})) } as never, 'default')
  setPrimaryGatewayConnection({ connectionId: 'homelab', mode: 'remote' })
  setConnection(descriptor('homelab'))
  configureGatewayRegistry({ onEvent: vi.fn(), onActiveRouteChanged: profile => $activeGatewayProfile.set(profile) })
  $showAllProfiles.set(false)
  newSessionInAgent({ connectionId: 'homelab', profile: 'default' })
  // Drain the real activation mutex used by the fire-and-forget agent action.
  await ensureGatewayAgent('homelab', 'default')
})

afterEach(() => {
  closeSecondaryGateways()
  $newChatRoute.set(null)
  $defaultProfileRoute.set(null)
  window.history.replaceState({}, '', '/')
})

it("asks for the keyboard when New chat was the user's own, not when it was spoken", () => {
  expect($freshSessionRequestOptions.get().byHand).toBe(true)
  newSessionInAgent({ connectionId: 'homelab', profile: 'default' }, { byHand: false })
  expect($freshSessionRequestOptions.get().byHand).toBe(false)
})

it('re-homes an explicit draft with the selected source, including the return trip', async () => {
  for (const connectionId of ['local', 'homelab']) {
    await selectConnection(connectionId)
    expect($activeConnectionId.get()).toBe(connectionId)
    expect(activeGatewayConnectionId()).toBe(connectionId)
    expect(resolveNewChatOwnerRoute()).toEqual({ connectionId, profile: 'default' })
  }
})

it('re-homes a fresh draft when leaving All profiles on the already active source', async () => {
  $newChatRoute.set({ connectionId: 'local', profile: 'default' })
  $showAllProfiles.set(true)
  await selectConnection('homelab')
  expect(resolveNewChatOwnerRoute()).toEqual({ connectionId: 'homelab', profile: 'default' })
})

it('keeps a draft the user pinned while the silent boot restore was in flight', async () => {
  // No active source yet: selectConnection runs as the boot-time restore.
  setConnection(null)
  expect($activeConnectionId.get()).toBeNull()
  const route = $newChatRoute.get()
  await selectConnection('local')
  expect($newChatRoute.get()).toEqual(route)
  expect(resolveNewChatOwnerRoute()).toEqual(route)
})

it('preserves the explicit draft when the target dial fails', async () => {
  const route = $newChatRoute.get()
  getConnectionFor.mockRejectedValueOnce(new Error('offline'))
  await expect(selectConnection('local')).rejects.toThrow('offline')
  expect($newChatRoute.get()).toEqual(route)
  expect(resolveNewChatOwnerRoute()).toEqual(route)
})

it('does not overwrite a newer draft when remembering a committed switch settles late', async () => {
  const remembered = deferred<{ ok: boolean; registry: DesktopConnectionsRegistry }>()
  Object.assign(window.hermesDesktop!, {
    connections: {
      setLastUsed: vi.fn().mockReturnValueOnce(remembered.promise).mockResolvedValue({ ok: true, registry })
    }
  })
  const first = selectConnection('local')
  await vi.waitFor(() => expect(window.hermesDesktop!.connections!.setLastUsed).toHaveBeenCalled())
  await selectConnection('homelab')
  const route = { connectionId: 'homelab', profile: 'default' }
  $newChatRoute.set(route)
  remembered.resolve({ ok: true, registry })
  await first
  expect($newChatRoute.get()).toEqual(route)
  expect(resolveNewChatOwnerRoute()).toEqual(route)
})

it('keeps a newer agent draft started while an ordinary switch is still bookkeeping', async () => {
  const withOther: DesktopConnectionsRegistry = {
    ...registry,
    connections: [
      ...registry.connections,
      { id: 'other', kind: 'remote', label: 'Other', tokenSet: true, tokenPreview: null }
    ]
  }

  setConnectionsRegistry(withOther)
  const remembered = deferred<{ ok: boolean; registry: DesktopConnectionsRegistry }>()
  Object.assign(window.hermesDesktop!, {
    connections: {
      setLastUsed: vi.fn().mockReturnValueOnce(remembered.promise).mockResolvedValue({ ok: true, registry: withOther })
    }
  })
  const first = selectConnection('local')
  await vi.waitFor(() => expect(window.hermesDesktop!.connections!.setLastUsed).toHaveBeenCalled())
  // The newer draft's source is still dialing, so local stays in the foreground.
  const dial = deferred<HermesConnection>()
  getConnectionFor.mockImplementation(async ({ connectionId, profile }) =>
    connectionId === 'other' ? dial.promise : descriptor(connectionId, profile)
  )
  newSessionInAgent({ connectionId: 'other', profile: 'default' })
  remembered.resolve({ ok: true, registry: withOther })
  await first
  const foreground = activeGatewayConnectionId()
  const owner = resolveNewChatOwnerRoute()
  // Settle the held dial before asserting so a failure can't wedge the mutex.
  dial.resolve(descriptor('other'))
  await ensureGatewayAgent('other', 'default')
  expect(foreground).toBe('local')
  expect(owner).toEqual({ connectionId: 'other', profile: 'default' })
  expect(resolveNewChatOwnerRoute()).toEqual({ connectionId: 'other', profile: 'default' })
})

it('does not let a superseded dial clear a newer explicit draft', async () => {
  const dial = deferred<HermesConnection>()
  getConnectionFor.mockImplementationOnce(() => dial.promise)
  const first = selectConnection('local')
  await vi.waitFor(() => expect(getConnectionFor).toHaveBeenCalled())
  await selectConnection('homelab')
  const route = { connectionId: 'homelab', profile: 'default' }
  $newChatRoute.set(route)
  dial.resolve(descriptor('local'))
  await first
  expect($newChatRoute.get()).toEqual(route)
  expect(resolveNewChatOwnerRoute()).toEqual(route)
})

it('keeps an already-connected unnamed legacy backend instead of the saved remote primary', () => {
  // Main resolves a legacy backend itself (an explicit default with no
  // connectionId, or a remote the registry cannot name) and startup restore
  // keeps it. New chat belongs on that source, not on the saved registry primary.
  const gatewayState = $gatewayState.get()

  try {
    setPrimaryGatewayConnection(null)
    setConnection({ ...descriptor('local'), connectionId: undefined, mode: 'remote' } as never)
    setGatewayState('open')
    $newChatRoute.set(null)
    $newChatProfile.set(null)
    $newChatConnectionId.set(null)

    expect(activeGatewayConnectionId()).toBeNull()
    expect(resolveNewChatOwnerRoute()).toBeNull()
  } finally {
    setGatewayState(gatewayState)
  }
})

it('keeps an established unnamed legacy backend through a socket drop', () => {
  const gatewayState = $gatewayState.get()

  try {
    setPrimaryGatewayConnection(null)
    setConnection({ ...descriptor('local'), connectionId: undefined, mode: 'remote' } as never)
    setGatewayState('closed')
    $newChatRoute.set(null)
    $newChatProfile.set('work')
    $newChatConnectionId.set(null)

    expect(activeGatewayConnectionId()).toBeNull()
    expect(resolveNewChatOwnerRoute()).toBeNull()
  } finally {
    setGatewayState(gatewayState)
  }
})

it('routes a genuine startup to the saved default connection AND profile before a connection resolves', () => {
  setPrimaryGatewayConnectionId(null, null)
  setConnection(null)
  $defaultProfileRoute.set({ connectionId: 'office', profile: 'work' })
  $newChatRoute.set(null)
  $newChatProfile.set(null)
  $newChatConnectionId.set(null)

  expect(activeGatewayConnectionId()).toBeNull()
  expect(resolveNewChatOwnerRoute()).toEqual({ connectionId: 'office', profile: 'work' })
})

it('lets the restart-on-connection window resolve its own target instead of the saved default', () => {
  setPrimaryGatewayConnectionId(null, null)
  setConnection(null)
  $defaultProfileRoute.set({ connectionId: 'office', profile: 'work' })
  $newChatRoute.set(null)
  $newChatProfile.set(null)
  $newChatConnectionId.set(null)
  window.history.replaceState({}, '', '/?restarted=1')

  expect(resolveNewChatOwnerRoute()).toBeNull()
})

it('routes a genuine startup to the saved remote primary before a connection resolves', () => {
  setPrimaryGatewayConnection(null)
  setConnection(null)
  $newChatRoute.set(null)
  $newChatProfile.set(null)
  $newChatConnectionId.set(null)

  expect(activeGatewayConnectionId()).toBeNull()
  expect(resolveNewChatOwnerRoute()).toEqual({ connectionId: 'homelab', profile: 'default' })
})

it('pins a fresh draft to the registry source while the window route has not settled', () => {
  // A boot, a primary apply or an SSH reconnect reseeds the primary route; the
  // window is still attached to the registry source, and a null owner here made
  // session creation (and every prompt in it) fall through the LEGACY profile
  // door onto THIS machine's pool (HADESK-1362).
  $newChatRoute.set(null)
  $newChatProfile.set(null)
  $newChatConnectionId.set(null)
  setPrimaryGatewayConnectionId(null, null)

  expect(activeGatewayConnectionId()).toBeNull()
  expect(resolveNewChatOwnerRoute()).toEqual({ connectionId: 'homelab', profile: 'default' })
})

it('keeps the legacy door on a legacy local secondary window instead of the remote primary', async () => {
  // A local pooled profile socket has no registry connectionId. Pinning the
  // remote registry primary there would move that profile's chat to 'homelab'.
  Object.assign(window.hermesDesktop!, {
    getConnection: vi.fn(async (profile?: string) => ({ ...descriptor('local', profile ?? 'default'), connectionId: undefined }))
  })
  getConnectionFor.mockImplementation(async ({ connectionId, profile }) =>
    connectionId
      ? descriptor(connectionId, profile)
      : ({ ...descriptor('local', profile), connectionId: undefined } as never)
  )
  await ensureGatewayForProfile('work')
  $newChatRoute.set(null)
  $newChatProfile.set(null)
  $newChatConnectionId.set(null)

  expect(activeGatewayConnectionId()).toBeNull()
  expect(resolveNewChatOwnerRoute()).toBeNull()
})

it('keeps the legacy door in an un-relayed Webapp tab', () => {
  document.documentElement.dataset.hermesDesktopHost = 'browser'

  try {
    setPrimaryGatewayConnectionId(null, null)
    $newChatRoute.set(null)
    $newChatProfile.set(null)
    $newChatConnectionId.set(null)

    expect(resolveNewChatOwnerRoute()).toBeNull()
  } finally {
    delete document.documentElement.dataset.hermesDesktopHost
  }
})

it('keeps the legacy profile door while a This-device registry primary is attached', () => {
  setConnectionsRegistry({ ...registry, primary: 'local' })
  $newChatRoute.set(null)
  $newChatProfile.set(null)
  $newChatConnectionId.set(null)
  setPrimaryGatewayConnectionId(null, null)

  expect(activeGatewayConnectionId()).toBeNull()
  expect(resolveNewChatOwnerRoute()).toBeNull()
})

it('keeps a named This-device profile and its project chats off the remote primary', async () => {
  await selectConnection('local')
  // What Electron answers a bare profile name with while the primary is remote.
  const getConnection = vi.fn(async (profile?: string) => ({ ...descriptor('homelab', profile), sharedPrimary: true }))
  Object.assign(window.hermesDesktop!, { getConnection })

  selectProfile('private')
  await vi.waitFor(() => expect($activeGatewayProfile.get()).toBe('private'))

  expect(getConnectionFor).toHaveBeenLastCalledWith(
    expect.objectContaining({ connectionId: 'local', profile: 'private' })
  )
  expect(getConnection).not.toHaveBeenCalled()
  expect(activeGatewayConnectionId()).toBe('local')

  // The project "+": a tile beside an occupied chat, and a fresh draft.
  expect(resolveActiveSourceOwnerRoute('private')).toEqual({ connectionId: 'local', profile: 'private' })
  startWorkspaceSession({
    activeSessionIdRef: { current: null },
    path: '/workspace/private',
    requestGateway: vi.fn(() => new Promise<never>(() => undefined)),
    startFreshSessionDraft: vi.fn()
  })
  expect(resolveNewChatOwnerRoute()).toEqual({ connectionId: 'local', profile: 'private' })
})

it.each([
  ['the primary is This device too', 'local', false],
  ['a Webapp tab sits on its serving origin', 'homelab', true]
])('keeps the legacy door for a named This-device profile when %s', async (_name, primary, browser) => {
  await selectConnection('local')
  setConnectionsRegistry({ ...registry, primary })

  if (browser) {
    document.documentElement.dataset.hermesDesktopHost = 'browser'
  }

  try {
    expect(resolveActiveSourceOwnerRoute('private')).toBeNull()
  } finally {
    delete document.documentElement.dataset.hermesDesktopHost
  }
})
