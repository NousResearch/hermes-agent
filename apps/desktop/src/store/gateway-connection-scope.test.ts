// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// Cross-connection event/prune scoping: every registered source exposes a
// 'default' profile (the roster force-unshifts it), so any consumer keyed by
// the bare profile name conflates two connected gateways' activity. These
// tests pin the composite (connectionId, profile) keying:
//  - pruneSecondaryGateways must NOT keep a registry-scoped socket alive off
//    another source's same-named profile (and vice versa) — registry entries
//    match only their composite backendScopeKey scope.
//  - the session-states scope ledger (recordSessionEventScope /
//    liveSessionScopes) turns registry-tagged live work into those composite
//    keep-set entries, and ignores untagged local/primary events.

const gatewayMocks = vi.hoisted(() => ({
  closed: [] as string[],
  setConnection: vi.fn()
}))

vi.mock('@/hermes', () => ({
  setApiRequestConnection: vi.fn(),
  HermesGateway: class {
    connectionState = 'closed'
    wsUrl = ''
    connect = async (wsUrl: string): Promise<void> => {
      this.wsUrl = wsUrl
      this.connectionState = 'open'
    }
    close = (): void => {
      gatewayMocks.closed.push(this.wsUrl)
      this.connectionState = 'closed'
    }
    onEvent = vi.fn(() => () => {})
    onState = vi.fn(() => () => {})
  }
}))
vi.mock('@/store/session', () => ({
  setConnection: gatewayMocks.setConnection,
  setGatewayState: vi.fn()
}))
vi.mock('@/store/notify-baseline', () => ({ markNativeNotifyBaseline: vi.fn() }))

const {
  activeGatewayConnectionId,
  closeLegacySecondaryGateways,
  closeSecondaryGateways,
  configureGatewayRegistry,
  ensureGatewayForAgent,
  ensureGatewayForProfile,
  openGatewayForAgent,
  pruneSecondaryGateways,
  setPrimaryGateway,
  setPrimaryGatewayConnectionId,
  SECONDARY_MIN_LIFETIME_MS
} = await import('./gateway')
const { dialedGatewayModeFor } = await import('./gateway-dialed-mode')

const { setApiRequestConnection } = await import('@/hermes')

function installDesktop(): void {
  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {
    getConnection: vi.fn(async () => ({
      authMode: 'token',
      profile: 'default',
      token: 't',
      wsUrl: 'wss://local.invalid/api/ws?token=t'
    })),
    getConnectionFor: vi.fn(async ({ connectionId, profile }: { connectionId: string; profile: string }) => ({
      authMode: 'token',
      connectionId,
      profile,
      token: 't',
      wsUrl: `wss://${connectionId}.invalid/api/ws?profile=${profile}`
    })),
    getGatewayWsUrlFor: vi.fn(
      async ({ connectionId, profile }: { connectionId: string; profile: string }) =>
        `wss://${connectionId}.invalid/api/ws?profile=${profile}`
    )
  }
}

beforeEach(() => {
  installDesktop()
  configureGatewayRegistry({ onEvent: vi.fn() })
  setPrimaryGateway({ connectionState: 'open' } as never, 'default')
  gatewayMocks.closed = []
})

afterEach(() => {
  closeSecondaryGateways()
  vi.clearAllMocks()
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

describe('primary gateway registry scope', () => {
  it('publishes a registered primary connection id for ambient API/WebSocket helpers', () => {
    setPrimaryGateway({ connectionState: 'open' } as never, 'default')
    setPrimaryGatewayConnectionId(' homelab-ssh ')

    expect(activeGatewayConnectionId()).toBe('homelab-ssh')
    expect(setApiRequestConnection).toHaveBeenLastCalledWith('homelab-ssh')
  })

  it('clears primary connection scope when the primary becomes legacy/local again', () => {
    setPrimaryGateway({ connectionState: 'open' } as never, 'default')
    setPrimaryGatewayConnectionId('homelab-ssh')
    setPrimaryGateway({ connectionState: 'open' } as never, 'default')

    expect(activeGatewayConnectionId()).toBeNull()
    expect(setApiRequestConnection).toHaveBeenLastCalledWith(null)
  })

  // The recorded route (id AND mode) describes one socket: re-publishing that socket keeps it, a
  // replacement socket starts unknown until its own route is recorded.
  it.each(['local', 'remote'] as const)(
    'keeps a %s primary route while the socket is reused and clears it when a new socket replaces it',
    mode => {
      const socket = { connectionState: 'open' } as never

      setPrimaryGateway(socket, 'default')
      setPrimaryGatewayConnectionId('primary-1', mode)
      setPrimaryGateway(socket, 'default')

      expect(dialedGatewayModeFor(null, 'default')).toBe(mode)
      expect(dialedGatewayModeFor('primary-1', 'default')).toBe(mode)
      expect(activeGatewayConnectionId()).toBe('primary-1')

      setPrimaryGateway({ connectionState: 'open' } as never, 'default')

      expect(dialedGatewayModeFor(null, 'default')).toBeNull()
      expect(dialedGatewayModeFor('primary-1', 'default')).toBeNull()
      expect(activeGatewayConnectionId()).toBeNull()
      expect(setApiRequestConnection).toHaveBeenLastCalledWith(null)
    }
  )

  it('records a primary re-dial made while a secondary scope is foregrounded (#95628 keeps ambient routing)', async () => {
    setPrimaryGateway({ connectionState: 'open' } as never, 'default')
    setPrimaryGatewayConnectionId('primary-vps')

    // Foreground Gateway B's composite scope (connectionId 'homelab').
    await expect(ensureGatewayForAgent('homelab', 'default')).resolves.toBe(true)
    vi.mocked(setApiRequestConnection).mockClear()

    // A connection apply re-dials the PRIMARY socket to another machine while
    // the secondary stays in front. Ambient requests still belong to the
    // secondary, but the primary must stop claiming the machine it left —
    // owner routing to 'primary-vps' would otherwise land on 'local'.
    setPrimaryGatewayConnectionId('local')
    expect(setApiRequestConnection).not.toHaveBeenCalled()

    await ensureGatewayForProfile('default')

    expect(activeGatewayConnectionId()).toBe('local')
    expect(setApiRequestConnection).toHaveBeenLastCalledWith('local')
  })
})

describe('pruneSecondaryGateways with registry-scoped entries', () => {
  // The min-lifetime grace (#94769) spares a freshly opened idle socket for
  // one prune tick, so reclamation assertions age the socket past the grace
  // window first; spare assertions are unaffected by aging.
  const pruneAged = (keep?: Set<string>) => {
    vi.useFakeTimers({ now: Date.now() + SECONDARY_MIN_LIFETIME_MS + 1_000 })
    pruneSecondaryGateways(keep ?? new Set())
    vi.useRealTimers()
  }

  it('keeps the previous source socket open when Sessions switches backends', async () => {
    await ensureGatewayForAgent('work', 'default')
    await ensureGatewayForAgent('homelab', 'default')

    // Source switching only changes the foreground route. Retaining the first
    // socket lets its live turn continue and keeps receiving completion events.
    expect(gatewayMocks.closed).toEqual([])
  })

  it("does not keep a registry socket alive off another source's same-named profile", async () => {
    // Gateway B's 'default' — the roster row (connectionId 'homelab', profile
    // 'default'). The keep-set carries the bare 'default' profile because the
    // LOCAL source has live work; that must not pin homelab's socket.
    await openGatewayForAgent('homelab', 'default')

    pruneAged(new Set(['default']))

    expect(gatewayMocks.closed).toEqual(['wss://homelab.invalid/api/ws?profile=default'])
  })

  it('a switch-phase dial (activationLease) survives a live-work recompute until its activation lands', async () => {
    // Phase one of the Sessions-switcher source switch: the target is opened
    // but not yet active and has no live work of its own. Another source's
    // streaming turn recomputes the keep-set mid-dial — that must not dispose
    // the socket the switch is about to activate (#89622 via #93937).
    await openGatewayForAgent('homelab', 'default', { activationLease: true })

    pruneSecondaryGateways(new Set(['default']))

    expect(gatewayMocks.closed).toEqual([])
  })

  it('keeps a registry socket whose composite scope has live work', async () => {
    await openGatewayForAgent('homelab', 'default')

    pruneSecondaryGateways(new Set(['conn:homelab::default']))

    expect(gatewayMocks.closed).toEqual([])
  })

  it('still keeps a local (profile-keyed) secondary via its bare profile name', async () => {
    await openGatewayForAgent(null, 'research')

    pruneAged(new Set(['research']))

    expect(gatewayMocks.closed).toEqual([])

    pruneAged()

    expect(gatewayMocks.closed).toHaveLength(1)
  })

  it('does not let a remote tile keep-set pin a local same-named secondary', async () => {
    // Chrome is on another profile so 'default' is a real secondary, not the
    // spared active key. A homelab bot tile keep-set must keep only the
    // composite scope — the local 'default' socket still idles out.
    setPrimaryGateway({ connectionState: 'open' } as never, 'research')
    await openGatewayForAgent(null, 'default')
    await openGatewayForAgent('homelab', 'default')

    pruneAged(new Set(['conn:homelab::default']))

    expect(gatewayMocks.closed).toEqual(['wss://local.invalid/api/ws?token=t'])
  })

  it('does not classify an explicit local registry source as legacy', async () => {
    await openGatewayForAgent(null, 'writer')
    await openGatewayForAgent('local', 'writer')

    expect(gatewayMocks.closed).toEqual([])

    closeLegacySecondaryGateways()

    // The bare profile socket follows the v1 mode configuration and is
    // retired. The explicit `local` registry socket is a v2 source and must
    // survive the mode apply just like a registered remote source.
    expect(gatewayMocks.closed).toEqual(['wss://local.invalid/api/ws?token=t'])
  })
})
