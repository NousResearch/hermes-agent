// @vitest-environment jsdom
import './use-first-run-onboarding'
import '@/store/connection-registry-state'
import '@/store/gateway'
import '@/store/gateway-primary-route'
import '@/store/gateway-switch'
import '@/store/live-sync'
import '@/store/onboarding-intro'
import '@/store/onboarding-presence'
import '@/store/onboarding-run'
import '@/store/session'
import '@/store/session-focus'
import '@/store/session-states'
import '@/store/shell-variant'
import '@/store/windows'

import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopConnectionKind, DesktopConnectionsRegistry, HermesConnection } from '@/global'
import type { OnboardingRequest } from '@/store/onboarding-run'

type HostWindow = Window & {
  __HERMES_AUTH_REQUIRED__?: boolean
  __HERMES_UI_SURFACE__?: string
}

const { FakeGateway } = vi.hoisted(() => ({
  FakeGateway: class {
    connectionState: 'closed' | 'open' = 'closed'

    async connect(): Promise<void> {
      this.connectionState = 'open'
    }

    close(): void {
      this.connectionState = 'closed'
    }

    onEvent = vi.fn(() => () => undefined)
    onRequest = vi.fn(() => () => undefined)
    onState = vi.fn(() => () => undefined)
  }
}))

interface RecordedCall {
  method: string
  params: Parameters<OnboardingRequest>[1]
  timeoutMs: number | undefined
}

function makeConnection(mode: 'local' | 'remote', connectionId?: string, profile = 'default'): HermesConnection {
  return {
    authMode: mode === 'local' ? 'native' : 'token',
    baseUrl: mode === 'local' ? 'http://127.0.0.1:8642' : 'https://remote.example',
    connectionId,
    isFullscreen: false,
    logs: [],
    mode,
    nativeOverlayWidth: 0,
    profile,
    token: mode === 'local' ? '' : 'tok',
    windowButtonPosition: null,
    wsUrl: mode === 'local' ? 'ws://127.0.0.1:8642/api/ws?native_dial=1' : 'wss://remote.example/api/ws?token=tok'
  }
}

vi.mock('@/hermes', async importOriginal => {
  const actual = await importOriginal<Record<string, unknown>>()

  return {
    ...actual,
    HermesGateway: FakeGateway
  }
})

const HMR_STATE_KEYS = [
  Symbol.for('hermes.desktop.gatewayRegistryState'),
  Symbol.for('hermes.desktop.primaryGatewayRoute'),
  Symbol.for('hermes.desktop.gatewayActivationEpoch')
]

async function loadFresh() {
  for (const key of HMR_STATE_KEYS) {
    Reflect.deleteProperty(globalThis, key)
  }

  vi.resetModules()

  const [
    hookMod,
    registryMod,
    gatewayMod,
    dialedModeMod,
    primaryRouteMod,
    switchMod,
    liveSyncMod,
    introMod,
    presenceMod,
    runMod,
    sessionMod,
    focusMod,
    statesMod,
    shellVariantMod
  ] = await Promise.all([
    import('./use-first-run-onboarding'),
    import('@/store/connection-registry-state'),
    import('@/store/gateway'),
    import('@/store/gateway-dialed-mode'),
    import('@/store/gateway-primary-route'),
    import('@/store/gateway-switch'),
    import('@/store/live-sync'),
    import('@/store/onboarding-intro'),
    import('@/store/onboarding-presence'),
    import('@/store/onboarding-run'),
    import('@/store/session'),
    import('@/store/session-focus'),
    import('@/store/session-states'),
    import('@/store/shell-variant')
  ])

  gatewayMod.setPrimaryGateway(new FakeGateway() as never, 'default')
  gatewayMod.setPrimaryGatewayConnection(null)
  sessionMod.$connection.set(null)
  sessionMod.$selectedStoredSessionId.set(null)
  switchMod.$gatewaySwitching.set(false)
  presenceMod.$onboardingDecided.set(false)
  introMod.$decideExit.set(null)
  shellVariantMod.$shellChoice.set(false)

  return {
    focus: focusMod,
    dialedMode: dialedModeMod,
    gateway: gatewayMod,
    hook: hookMod,
    intro: introMod,
    liveSync: liveSyncMod,
    presence: presenceMod,
    primaryRoute: primaryRouteMod,
    registry: registryMod,
    run: runMod,
    session: sessionMod,
    shellVariant: shellVariantMod,
    states: statesMod,
    sw: switchMod
  }
}

function makeBackend(answerNow?: { eligible: boolean; run: boolean }) {
  const calls: RecordedCall[] = []
  let resolveState: (value: { eligible: boolean; run: boolean }) => void = () => undefined

  const pendingState = new Promise<{ eligible: boolean; run: boolean }>(resolve => {
    resolveState = resolve
  })

  const request: OnboardingRequest = <T,>(
    method: string,
    params?: Parameters<OnboardingRequest>[1],
    timeoutMs?: number
  ): Promise<T> => {
    calls.push({ method, params, timeoutMs })

    if (method === 'onboarding.state') {
      const reply = answerNow ? Promise.resolve(answerNow) : pendingState

      return reply.then(state => ({ ...state, run_id: 'run-1', session_id: 'st-1' })) as Promise<T>
    }

    if (method === 'onboarding.start') {
      return Promise.resolve({
        resumed: false,
        run_id: 'run-1',
        session_id: 'rt-1',
        stored_session_id: 'st-1'
      }) as Promise<T>
    }

    return Promise.resolve({}) as Promise<T>
  }

  return { answer: resolveState, calls, request }
}

function registryOf(...connections: [id: string, kind: DesktopConnectionKind][]): DesktopConnectionsRegistry {
  return {
    connections: connections.map(([id, kind]) => ({ id, kind, label: id, tokenPreview: null, tokenSet: false })),
    primary: 'local',
    secureTokenStorage: true,
    version: 1
  }
}

const openChat = vi.fn(async (): Promise<void> => undefined)

function resetHostGlobals(): void {
  const win = window as HostWindow
  delete win.__HERMES_AUTH_REQUIRED__
  delete win.__HERMES_UI_SURFACE__
  Reflect.deleteProperty(window, 'hermesDesktop')
  globalThis.document.documentElement.removeAttribute('data-hermes-desktop-host')
  window.history.replaceState({}, '', '/')
}

function setDesktopBridge(bridge: Partial<Window['hermesDesktop']>): void {
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: bridge })
}

beforeEach(() => {
  resetHostGlobals()
  openChat.mockClear()
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  resetHostGlobals()
})

describe('useFirstRunOnboarding', () => {
  it('marks non-main windows decided immediately without calling onboarding.state', async () => {
    window.history.replaceState({}, '', '/?peer=1')
    const { hook, presence, run } = await loadFresh()
    const backend = makeBackend({ eligible: false, run: false })

    renderHook(() => hook.useFirstRunOnboarding(backend.request, openChat, true))

    expect(presence.$onboardingDecided.get()).toBe(true)
    expect(backend.calls).toEqual([])
    expect(run.$onboardingChatOpener.get()).toBeNull()
  })

  it.each([
    [
      'webapp surface',
      () => {
        ;(window as HostWindow).__HERMES_UI_SURFACE__ = 'webapp'
      }
    ],
    [
      'gated auth host',
      () => {
        ;(window as HostWindow).__HERMES_AUTH_REQUIRED__ = true
      }
    ],
    [
      'browser host marker',
      () => {
        globalThis.document.documentElement.dataset.hermesDesktopHost = 'browser'
      }
    ]
  ])(
    'marks browser-hosted Webapp (%s) decided immediately without onboarding.state while keeping opener',
    async (_label, setupHost) => {
      setupHost()
      const { hook, presence, run } = await loadFresh()
      const backend = makeBackend({ eligible: false, run: false })

      const { rerender } = renderHook(
        ({ gatewayOpen }) => hook.useFirstRunOnboarding(backend.request, openChat, gatewayOpen),
        { initialProps: { gatewayOpen: false } }
      )

      expect(presence.$onboardingDecided.get()).toBe(true)
      expect(run.$onboardingChatOpener.get()).toBe(openChat)
      expect(backend.calls).toEqual([])

      rerender({ gatewayOpen: true })

      expect(presence.$onboardingDecided.get()).toBe(true)
      expect(backend.calls).toEqual([])
    }
  )

  it('marks positively resolved native-remote Desktop decided immediately without onboarding.state', async () => {
    const { gateway, hook, presence, session } = await loadFresh()
    const backend = makeBackend({ eligible: false, run: false })
    const remoteConn = makeConnection('remote', 'vps')
    session.$connection.set(remoteConn)
    gateway.setPrimaryGatewayConnection(remoteConn)

    const { rerender } = renderHook(
      ({ gatewayOpen }) => hook.useFirstRunOnboarding(backend.request, openChat, gatewayOpen),
      { initialProps: { gatewayOpen: false } }
    )

    expect(presence.$onboardingDecided.get()).toBe(true)
    expect(backend.calls).toEqual([])

    rerender({ gatewayOpen: true })

    expect(presence.$onboardingDecided.get()).toBe(true)
    expect(backend.calls).toEqual([])
  })

  it('waits on unresolved native Desktop until the route resolves', async () => {
    const { gateway, hook, presence, session } = await loadFresh()
    const backend = makeBackend()

    renderHook(() => hook.useFirstRunOnboarding(backend.request, openChat, true))

    expect(presence.$onboardingDecided.get()).toBe(false)
    expect(backend.calls).toEqual([])

    const localConn = makeConnection('local', 'local')
    act(() => {
      session.$connection.set(localConn)
      gateway.setPrimaryGatewayConnection(localConn)
    })

    expect(backend.calls).toEqual([{ method: 'onboarding.state', params: {}, timeoutMs: 0 }])
    expect(presence.$onboardingDecided.get()).toBe(false)

    await act(async () => {
      backend.answer({ eligible: false, run: false })
      await Promise.resolve()
    })

    expect(presence.$onboardingDecided.get()).toBe(true)
  })

  it('skips onboarding.state on remote primary when selectionRevision skipped publish(conn) and $connection is null', async () => {
    const { gateway, hook, presence, session } = await loadFresh()
    const backend = makeBackend({ eligible: false, run: false })
    session.$connection.set(null)
    gateway.setPrimaryGatewayConnection(makeConnection('remote', 'vps'))

    renderHook(() => hook.useFirstRunOnboarding(backend.request, openChat, true))

    expect(presence.$onboardingDecided.get()).toBe(true)
    expect(backend.calls).toEqual([])
  })

  it('follows an active local secondary even when the window primary is remote', async () => {
    const { gateway, hook, presence, session } = await loadFresh()
    const backend = makeBackend()
    const remotePrimary = makeConnection('remote', 'vps')
    const localSecondary = makeConnection('local', 'local', 'work')

    gateway.setPrimaryGatewayConnection(remotePrimary)
    setDesktopBridge({
      getConnectionFor: vi.fn(async () => localSecondary),
      getGatewayWsUrlFor: vi.fn(async () => localSecondary.wsUrl)
    })
    await gateway.ensureGatewayForAgent('local', 'work')
    session.$connection.set(localSecondary)

    renderHook(() => hook.useFirstRunOnboarding(backend.request, openChat, true))

    expect(presence.$onboardingDecided.get()).toBe(false)
    expect(backend.calls).toEqual([{ method: 'onboarding.state', params: {}, timeoutMs: 0 }])

    await act(async () => {
      backend.answer({ eligible: false, run: false })
      await Promise.resolve()
    })
    expect(presence.$onboardingDecided.get()).toBe(true)
  })

  it('skips onboarding.state when an active remote secondary is foregrounded beside a local primary', async () => {
    const { gateway, hook, presence, session } = await loadFresh()
    const backend = makeBackend({ eligible: false, run: false })
    const localPrimary = makeConnection('local', 'local')
    const remoteSecondary = makeConnection('remote', 'vps', 'default')

    gateway.setPrimaryGatewayConnection(localPrimary)
    setDesktopBridge({
      getConnectionFor: vi.fn(async () => remoteSecondary),
      getGatewayWsUrlFor: vi.fn(async () => remoteSecondary.wsUrl)
    })
    await gateway.ensureGatewayForAgent('vps', 'default')
    session.$connection.set(remoteSecondary)

    renderHook(() => hook.useFirstRunOnboarding(backend.request, openChat, true))

    expect(presence.$onboardingDecided.get()).toBe(true)
    expect(backend.calls).toEqual([])
  })

  it('preserves native-local NO_DEADLINE decision and 15s Continue affordance', async () => {
    vi.useFakeTimers()
    const { gateway, hook, intro, liveSync, presence, session } = await loadFresh()
    const backend = makeBackend()
    const localConn = makeConnection('local', 'local')
    session.$connection.set(localConn)
    gateway.setPrimaryGatewayConnection(localConn)

    renderHook(() => hook.useFirstRunOnboarding(backend.request, openChat, true))

    expect(backend.calls).toEqual([{ method: 'onboarding.state', params: {}, timeoutMs: 0 }])
    expect(presence.$onboardingDecided.get()).toBe(false)

    act(() => {
      liveSync.noteGatewayReady()
    })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(presence.ONBOARDING_DECIDE_OFFER_MS - 1_000)
    })
    expect(intro.$decideExit.get()).toBeNull()

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1_000)
    })
    expect(intro.$decideExit.get()).not.toBeNull()

    act(() => {
      intro.$decideExit.get()?.()
    })
    expect(presence.$onboardingDecided.get()).toBe(true)

    await act(async () => {
      backend.answer({ eligible: true, run: true })
      await Promise.resolve()
    })
    expect(backend.calls.map(call => call.method)).toEqual(['onboarding.state'])
  })

  it('runs local first-run onboarding after an Electron remote-to-local soft re-home', async () => {
    const { gateway, hook, presence, session, sw } = await loadFresh()
    const backend = makeBackend()
    const remoteConn = makeConnection('remote', 'vps')
    const localConn = makeConnection('local', 'local')

    session.$connection.set(remoteConn)
    gateway.setPrimaryGatewayConnection(remoteConn)

    const { rerender } = renderHook(
      ({ gatewayOpen }) => hook.useFirstRunOnboarding(backend.request, openChat, gatewayOpen),
      { initialProps: { gatewayOpen: true } }
    )

    expect(presence.$onboardingDecided.get()).toBe(true)
    expect(backend.calls).toEqual([])

    let token!: ReturnType<typeof sw.beginGatewaySwitch>
    act(() => {
      token = sw.beginGatewaySwitch()
    })
    rerender({ gatewayOpen: false })

    expect(presence.$onboardingDecided.get()).toBe(false)
    expect(backend.calls).toEqual([])

    act(() => {
      session.$connection.set(localConn)
      gateway.setPrimaryGatewayConnection(localConn)
      sw.endGatewaySwitch(token)
    })
    rerender({ gatewayOpen: true })

    expect(backend.calls).toEqual([{ method: 'onboarding.state', params: {}, timeoutMs: 0 }])
    expect(presence.$onboardingDecided.get()).toBe(false)

    await act(async () => {
      backend.answer({ eligible: false, run: false })
      await Promise.resolve()
    })
    expect(presence.$onboardingDecided.get()).toBe(true)
  })

  it('marks decided again without RPC after a remote-to-remote soft re-home', async () => {
    const { gateway, hook, presence, session, sw } = await loadFresh()
    const backend = makeBackend({ eligible: false, run: false })
    const remoteA = makeConnection('remote', 'vps-a')
    const remoteB = makeConnection('remote', 'vps-b')

    session.$connection.set(remoteA)
    gateway.setPrimaryGatewayConnection(remoteA)

    const { rerender } = renderHook(
      ({ gatewayOpen }) => hook.useFirstRunOnboarding(backend.request, openChat, gatewayOpen),
      { initialProps: { gatewayOpen: true } }
    )

    expect(presence.$onboardingDecided.get()).toBe(true)

    let token!: ReturnType<typeof sw.beginGatewaySwitch>
    act(() => {
      token = sw.beginGatewaySwitch()
    })
    rerender({ gatewayOpen: false })
    expect(presence.$onboardingDecided.get()).toBe(false)

    act(() => {
      session.$connection.set(remoteB)
      gateway.setPrimaryGatewayConnection(remoteB)
      sw.endGatewaySwitch(token)
    })
    rerender({ gatewayOpen: true })

    expect(presence.$onboardingDecided.get()).toBe(true)
    expect(backend.calls).toEqual([])
  })

  it('does not re-run local first-run onboarding after local-to-remote-to-local soft re-home', async () => {
    const { gateway, hook, presence, session, sw } = await loadFresh()
    const backend = makeBackend({ eligible: false, run: false })
    const localConn = makeConnection('local', 'local')
    const remoteConn = makeConnection('remote', 'vps')

    session.$connection.set(localConn)
    gateway.setPrimaryGatewayConnection(localConn)

    const { rerender } = renderHook(
      ({ gatewayOpen }) => hook.useFirstRunOnboarding(backend.request, openChat, gatewayOpen),
      { initialProps: { gatewayOpen: true } }
    )

    await act(async () => {
      await Promise.resolve()
    })
    expect(backend.calls).toHaveLength(1)
    expect(presence.$onboardingDecided.get()).toBe(true)

    act(() => {
      const token = sw.beginGatewaySwitch()
      session.$connection.set(remoteConn)
      gateway.setPrimaryGatewayConnection(remoteConn)
      sw.endGatewaySwitch(token)
    })
    rerender({ gatewayOpen: true })
    expect(presence.$onboardingDecided.get()).toBe(true)

    act(() => {
      const token = sw.beginGatewaySwitch()
      session.$connection.set(localConn)
      gateway.setPrimaryGatewayConnection(localConn)
      sw.endGatewaySwitch(token)
    })
    rerender({ gatewayOpen: true })

    await act(async () => {
      await Promise.resolve()
    })
    expect(backend.calls).toHaveLength(1)
    expect(presence.$onboardingDecided.get()).toBe(true)
  })

  it('skips onboarding.state when the focused session tile routes to a remote owner beside a local primary', async () => {
    const { gateway, hook, presence, session, states } = await loadFresh()
    const backend = makeBackend({ eligible: false, run: false })
    const localConn = makeConnection('local', 'local')

    session.$connection.set(localConn)
    gateway.setPrimaryGatewayConnection(localConn)
    states.$sessionTiles.set([
      {
        ownerRoute: { connectionId: 'vps', mode: 'remote', profile: 'default' },
        storedSessionId: 'remote-tile-1'
      } as never
    ])
    session.$selectedStoredSessionId.set('remote-tile-1')

    renderHook(() => hook.useFirstRunOnboarding(backend.request, openChat, true))

    expect(presence.$onboardingDecided.get()).toBe(true)
    expect(backend.calls).toEqual([])
  })

  it.each([
    {
      expectedCalls: [],
      label: 'the registry lists as remote beside a local primary',
      owner: 'vps',
      primary: 'local' as const,
      registry: registryOf(['local', 'local'], ['vps', 'ssh'])
    },
    {
      expectedCalls: [],
      label: 'the loaded registry does not list beside a local primary',
      owner: 'vps',
      primary: 'local' as const,
      registry: registryOf(['local', 'local'])
    },
    {
      expectedCalls: [],
      label: 'a build with no connection registry cannot name beside a local primary',
      owner: 'vps',
      primary: 'local' as const,
      registry: null
    },
    {
      expectedCalls: ['onboarding.state'],
      label: 'the registry lists as local beside a remote primary',
      owner: 'local',
      primary: 'remote' as const,
      registry: registryOf(['local', 'local'], ['vps', 'ssh'])
    }
  ])(
    'decides a focused session by its undialed, modeless owner that $label',
    async ({ expectedCalls, owner, primary, registry: listed }) => {
      const { gateway, hook, presence, registry, session, states } = await loadFresh()
      const backend = makeBackend()
      const primaryConn = primary === 'local' ? makeConnection('local', 'local') : makeConnection('remote', 'vps')

      session.$connection.set(primaryConn)
      gateway.setPrimaryGatewayConnection(primaryConn)
      registry.$connectionsRegistry.set(listed)
      states.$sessionTiles.set([
        { ownerRoute: { connectionId: owner, profile: 'work' }, storedSessionId: 'owned-tile-1' } as never
      ])
      session.$selectedStoredSessionId.set('owned-tile-1')

      renderHook(() => hook.useFirstRunOnboarding(backend.request, openChat, true))

      expect(backend.calls.map(call => call.method)).toEqual(expectedCalls)
      expect(presence.$onboardingDecided.get()).toBe(expectedCalls.length === 0)
    }
  )

  it.each([
    ['a modeless owner', undefined],
    ['a Bot Mode owner stamped local from its connection', 'local' as const]
  ])(
    'trusts the dialed socket over the registry kind and a stamped mode for %s on a local-entry remote override',
    async (_label, stampedMode) => {
      const { dialedMode, gateway, hook, presence, registry, session, states } = await loadFresh()
      const backend = makeBackend({ eligible: false, run: false })
      const localPrimary = makeConnection('local', 'local')
      const overrideBackend = makeConnection('remote', 'local', 'work')

      session.$connection.set(localPrimary)
      gateway.setPrimaryGatewayConnection(localPrimary)
      registry.$connectionsRegistry.set(registryOf(['local', 'local']))
      setDesktopBridge({
        getConnectionFor: vi.fn(async () => overrideBackend),
        getGatewayWsUrlFor: vi.fn(async () => overrideBackend.wsUrl)
      })
      await gateway.ensureGatewayForAgent('local', 'work')
      expect(dialedMode.dialedGatewayModeFor('local', 'work')).toBe('remote')
      states.$sessionTiles.set([
        {
          ownerRoute: { connectionId: 'local', mode: stampedMode, profile: 'work' },
          storedSessionId: 'override-tile-1'
        } as never
      ])
      session.$selectedStoredSessionId.set('override-tile-1')

      renderHook(() => hook.useFirstRunOnboarding(backend.request, openChat, true))

      expect(backend.calls).toEqual([])
      expect(presence.$onboardingDecided.get()).toBe(true)
    }
  )

  it('waits for the connection registry before deciding a focused modeless owner beside a local primary', async () => {
    const { gateway, hook, presence, registry, session, states } = await loadFresh()
    const backend = makeBackend()
    const localConn = makeConnection('local', 'local')

    setDesktopBridge({ connections: { list: vi.fn(() => new Promise(() => undefined)) } } as never)
    session.$connection.set(localConn)
    gateway.setPrimaryGatewayConnection(localConn)
    states.$sessionTiles.set([
      { ownerRoute: { connectionId: 'vps', profile: 'default' }, storedSessionId: 'remote-tile-1' } as never
    ])
    session.$selectedStoredSessionId.set('remote-tile-1')

    const { rerender } = renderHook(
      ({ gatewayOpen }) => hook.useFirstRunOnboarding(backend.request, openChat, gatewayOpen),
      { initialProps: { gatewayOpen: false } }
    )

    expect(presence.$onboardingDecided.get()).toBe(false)
    expect(backend.calls).toEqual([])

    act(() => {
      registry.$connectionsRegistry.set(registryOf(['local', 'local'], ['vps', 'ssh']))
    })

    expect(presence.$onboardingDecided.get()).toBe(true)

    rerender({ gatewayOpen: true })

    expect(presence.$onboardingDecided.get()).toBe(true)
    expect(backend.calls).toEqual([])
  })

  it('releases the hold without onboarding.state once the gateway opens and the registry read never landed', async () => {
    const { gateway, hook, presence, session, states } = await loadFresh()
    const backend = makeBackend()
    const localConn = makeConnection('local', 'local')

    setDesktopBridge({ connections: { list: vi.fn(() => Promise.reject(new Error('registry read failed'))) } } as never)
    session.$connection.set(localConn)
    gateway.setPrimaryGatewayConnection(localConn)
    states.$sessionTiles.set([
      { ownerRoute: { connectionId: 'vps', profile: 'default' }, storedSessionId: 'remote-tile-1' } as never
    ])
    session.$selectedStoredSessionId.set('remote-tile-1')

    const { rerender } = renderHook(
      ({ gatewayOpen }) => hook.useFirstRunOnboarding(backend.request, openChat, gatewayOpen),
      { initialProps: { gatewayOpen: false } }
    )

    expect(presence.$onboardingDecided.get()).toBe(false)

    rerender({ gatewayOpen: true })

    expect(presence.$onboardingDecided.get()).toBe(true)
    expect(backend.calls).toEqual([])
  })

  it('also skips setup-guide onboarding.state on Webapp and remote gateways in redesign mode', async () => {
    ;(window as HostWindow).__HERMES_UI_SURFACE__ = 'webapp'
    const { gateway, hook, presence, session, shellVariant } = await loadFresh()
    shellVariant.$shellChoice.set(true)
    const backend = makeBackend({ eligible: false, run: false })
    const localConn = makeConnection('local', 'local')
    session.$connection.set(localConn)
    gateway.setPrimaryGatewayConnection(localConn)

    renderHook(() => hook.useFirstRunOnboarding(backend.request, openChat, true))

    expect(presence.$onboardingDecided.get()).toBe(true)
    expect(backend.calls).toEqual([])
  })
})
