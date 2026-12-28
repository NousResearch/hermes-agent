import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { VoiceLiveStatus } from '@/lib/voice-live'
import type * as VoiceLiveModule from '@/lib/voice-live'
import type * as GrantModule from '@/lib/voice-live-grant'

const { fetches, request, requestAgent, route } = vi.hoisted(() => ({
  fetches: [] as Array<{ resolve: (status: null | VoiceLiveStatus) => void; scope?: unknown }>,
  request: vi.fn(async (_profile: string, _method: string, _params?: Record<string, unknown>) => undefined),
  requestAgent: vi.fn(
    async (_connectionId: null | string, _profile: string, _method: string, _params?: Record<string, unknown>) =>
      undefined
  ),
  route: { connectionId: 'conn-a', profile: 'work' }
}))

vi.mock('@/store/gateway', () => ({
  activeGatewayConnectionId: () => route.connectionId,
  activeGatewayProfileKey: () => route.profile,
  requestGatewayForAgent: requestAgent,
  requestGatewayForProfile: request
}))

// `viaTransport.on`: the real fetch, through the real GET coalescer, onto a stub transport.
const viaTransport = vi.hoisted(() => ({ on: false }))

vi.mock('@/lib/voice-live', async importOriginal => {
  const real = await importOriginal<typeof VoiceLiveModule>()

  return {
    ...real,
    fetchVoiceLiveStatus: (...args: Parameters<typeof real.fetchVoiceLiveStatus>) =>
      viaTransport.on
        ? real.fetchVoiceLiveStatus(...args)
        : new Promise<null | VoiceLiveStatus>(resolve => {
            fetches.push({ resolve, scope: args[0] })
          })
  }
})

const clearGrants = vi.hoisted(() => vi.fn())

vi.mock('@/lib/voice-live-grant', async importOriginal => {
  const real = await importOriginal<typeof GrantModule>()

  return {
    ...real,
    clearLiveGrants: () => (clearGrants(), real.clearLiveGrants())
  }
})

const { $desktopOnboarding } = await import('@/store/onboarding')
const { $apiRequestScope, resolveOwnerNow } = await import('@/api/client')
const { takeLiveGrant } = await import('@/lib/voice-live-grant')
const readyEngine = { available: true, model: '', reason: null, source: null, voice: '' }

const {
  $voiceLiveStatus,
  autoFallbackMode,
  liveEngineToStart,
  configuredVoiceChatMode,
  prewarmVoiceLive,
  engineStatusFor,
  refreshVoiceLiveStatus,
  refreshVoiceLiveStatuses,
  selectedVoiceChatMode,
  setVoiceChatMode,
  signInForLiveEngine,
  voiceLiveStatusFor
} = await import('./voice-live')
const { $voiceLiveOwnerStatuses, retainVoiceAction, retainVoiceLiveOwner } = await import('./voice-live-owners')

function status(mode: VoiceLiveStatus['mode'], extra: Partial<VoiceLiveStatus> = {}): VoiceLiveStatus {
  return {
    available: true,
    engines: {},
    greeting: true,
    mode,
    model: 'gpt-live-1',
    reason: null,
    selected: mode,
    voice: 'alloy',
    ...extra
  }
}

// Settle every outstanding fetch so no in-flight slot leaks into the next test.
async function drainFetches(): Promise<void> {
  while (fetches.length) {
    fetches.shift()?.resolve(null)
    await new Promise(resolve => setTimeout(resolve, 0))
  }
}

beforeEach(async () => {
  await drainFetches()
  route.connectionId = 'conn-a'
  route.profile = 'work'
  $voiceLiveStatus.set(null)
})

describe('setVoiceChatMode', () => {
  it('routes the write through the viewed profile, not the bare active socket', async () => {
    const pending = setVoiceChatMode('gpt-live')

    await vi.waitFor(() => expect(fetches).toHaveLength(1))
    fetches[0].resolve(null)
    await pending

    // `config.set` is profile-scoped on the backend: an unscoped write on the
    // shared-primary route edits the LAUNCH profile's config.yaml (#125969 class).
    expect(requestAgent).toHaveBeenCalledWith('conn-a', 'work', 'config.set', {
      key: 'voice.voice_chat_mode',
      profile: 'work',
      value: 'gpt-live'
    })
  })

  it('re-reads the status after the write instead of joining a pre-write fetch', async () => {
    void refreshVoiceLiveStatus()
    const pending = setVoiceChatMode('gpt-live')

    // Let the mocked config.set settle so the post-write re-read is issued.
    await new Promise(resolve => setTimeout(resolve, 0))
    expect(fetches).toHaveLength(2)

    fetches[0].resolve(status('chained'))
    fetches[1].resolve(status('gpt-live'))

    expect((await pending)?.mode).toBe('gpt-live')
    expect($voiceLiveStatus.get()?.mode).toBe('gpt-live')
  })
})

describe('refreshVoiceLiveStatus', () => {
  it('does not let the previous profile publish its status after a switch', async () => {
    const previous = refreshVoiceLiveStatus()
    route.profile = 'home'
    const current = refreshVoiceLiveStatus()

    expect(fetches).toHaveLength(2)
    fetches[1].resolve(status('chained'))
    await current
    fetches[0].resolve(status('gpt-live'))
    await previous

    expect($voiceLiveStatus.get()?.mode).toBe('chained')
  })

  it('shares one fetch between callers on the same scope', async () => {
    const first = refreshVoiceLiveStatus()
    const second = refreshVoiceLiveStatus()

    expect(fetches).toHaveLength(1)
    fetches[0].resolve(status('gpt-live'))

    expect(await first).toEqual(await second)
    expect($voiceLiveStatus.get()?.mode).toBe('gpt-live')
  })
})

describe('voice status per chat owner (#137801)', () => {
  it("keeps each owner's status and writes apart; a newer read always wins, through the real coalescer", async () => {
    const alpha = { connectionId: 'conn-a', profile: 'alpha' }
    const bot = { connectionId: 'conn-b', profile: 'bot' }
    const sent: Array<{ path?: string; profile?: string; resolve: (body: unknown) => void }> = []
    const api = vi.fn(
      (request: { path?: string; profile?: string }) =>
        new Promise(resolve => {
          sent.push({ path: request.path, profile: request.profile, resolve })
        })
    )
    const answer = (mode: string) => ({
      available: true,
      engines: {},
      mode,
      model: '',
      ok: true,
      selected: mode,
      voice: ''
    })
    const reads = (profile: string) =>
      sent.filter(request => request.profile === profile && request.path?.endsWith('/status'))
    const previousWindow = (globalThis as { window?: unknown }).window
    ;(globalThis as { window?: unknown }).window = { hermesDesktop: { api } }
    viaTransport.on = true
    const release = [retainVoiceLiveOwner(alpha), retainVoiceLiveOwner(bot)]

    try {
      // A → B → A: one read per owner in flight; an older reply for A lands last and loses.
      const first = refreshVoiceLiveStatus(alpha)
      const other = refreshVoiceLiveStatus(bot)
      const again = refreshVoiceLiveStatus(alpha)
      await vi.waitFor(() => expect(reads('bot').length * reads('alpha').length).toBeGreaterThan(0))
      reads('alpha').at(-1)?.resolve(answer('grok-live'))
      reads('alpha')
        .slice(0, -1)
        .forEach(request => request.resolve(answer('chained')))
      reads('bot')[0].resolve(answer('gemini-live'))
      await Promise.all([first, other, again])
      const alphaCount = reads('alpha').length
      expect(voiceLiveStatusFor(alpha)?.mode).toBe('grok-live')
      expect(voiceLiveStatusFor(bot)?.mode).toBe('gemini-live')
      expect($voiceLiveStatus.get()).toBeNull()

      // A read in flight when Bot's engine is picked answers for the old config: the post-write
      // read is its own request, not that one handed back by the coalescer.
      const stale = refreshVoiceLiveStatus(bot)
      await vi.waitFor(() => expect(reads('bot')).toHaveLength(2))
      requestAgent.mockClear()
      const write = setVoiceChatMode('chained', bot)
      await vi.waitFor(() => expect(reads('bot')).toHaveLength(3))
      reads('bot')[2].resolve(answer('chained'))
      reads('bot')[1].resolve(answer('gemini-live'))
      await Promise.all([stale, write])

      expect(requestAgent).toHaveBeenCalledWith('conn-b', 'bot', 'config.set', {
        key: 'voice.voice_chat_mode',
        profile: 'bot',
        value: 'chained'
      })
      expect(voiceLiveStatusFor(bot)?.mode).toBe('chained')
      expect(voiceLiveStatusFor(alpha)?.mode).toBe('grok-live')

      // An owner without a connection lives on the active one: written there, not to a local pool.
      const partial = setVoiceChatMode('auto', { connectionId: null, profile: 'bot' })
      await vi.waitFor(() => expect(reads('bot')).toHaveLength(4))
      reads('bot')[3].resolve(answer('auto'))
      await partial
      expect(requestAgent).toHaveBeenLastCalledWith('conn-a', 'bot', 'config.set', {
        key: 'voice.voice_chat_mode',
        profile: 'bot',
        value: 'auto'
      })

      // Unmounting the last composer on an owner drops its entry, and a read still in flight then
      // neither recreates it nor is joined by the remounted composer's read.
      const late = refreshVoiceLiveStatus(alpha)
      await vi.waitFor(() => expect(reads('alpha').length).toBeGreaterThan(alphaCount))
      release.forEach(drop => drop())
      expect(voiceLiveStatusFor(alpha)).toBeNull()
      reads('alpha').at(-1)?.resolve(answer('gemini-live'))
      await late
      expect(voiceLiveStatusFor(alpha)).toBeNull()
      release.push(retainVoiceLiveOwner(alpha))
      const before = reads('alpha').length
      void refreshVoiceLiveStatus(alpha)
      await vi.waitFor(() => expect(reads('alpha')).toHaveLength(before + 1))
      reads('alpha').at(-1)?.resolve(answer('chained'))

      // An ambient composer's action writes with its resolved owner (the active route's agent): the
      // ambient status that composer reads is re-read too, not only that owner's entry.
      const ambientReads = () => sent.filter(request => !request.profile && request.path?.endsWith('/status'))
      const ambientBefore = ambientReads().length
      const resolvedWrite = setVoiceChatMode('gpt-live', { connectionId: 'conn-a', profile: 'work' })
      await vi.waitFor(() => expect(ambientReads()).toHaveLength(ambientBefore + 1))
      ambientReads().at(-1)?.resolve(answer('gpt-live'))
      reads('work').at(-1)?.resolve(answer('gpt-live'))
      await resolvedWrite
      expect($voiceLiveStatus.get()?.mode).toBe('gpt-live')

      // An engine pick in an ambient composer also re-reads another mounted pane's entry for that
      // same agent (a tile naming conn-a/work explicitly), so its next call starts the new engine.
      const workPane = { connectionId: 'conn-a', profile: 'work' }
      release.push(retainVoiceLiveOwner(workPane))
      const workBefore = reads('work').length
      const ambientPick = setVoiceChatMode('chained')
      await vi.waitFor(() => expect(reads('work')).toHaveLength(workBefore + 1))
      reads('work').at(-1)?.resolve(answer('chained'))
      ambientReads().at(-1)?.resolve(answer('chained'))
      await ambientPick
      await vi.waitFor(() => expect(voiceLiveStatusFor(workPane)?.mode).toBe('chained'))

      // The destination is captured before a write or sign-in starts: when the route switches to
      // another agent meanwhile, the ambient slot (now that other agent) is not re-read for it.
      const ambientCount = ambientReads().length
      const racedWrite = setVoiceChatMode('auto')
      route.profile = 'home'
      await Promise.race([racedWrite, new Promise(resolve => setTimeout(resolve, 50))])
      const raced = ambientReads().slice(ambientCount)
      raced.forEach(request => request.resolve(answer('auto')))
      expect(raced).toHaveLength(0)
      route.profile = 'work'
      signInForLiveEngine('xai-oauth')
      route.profile = 'home'
      $desktopOnboarding.set({ ...$desktopOnboarding.get(), requested: false })
      await new Promise(resolve => setTimeout(resolve, 0))
      const signedIn = ambientReads().slice(ambientCount)
      signedIn.forEach(request => request.resolve(answer('auto')))
      expect(signedIn).toHaveLength(0)
      route.profile = 'work'

      // A grant warmed by an ambient composer is the one its call takes (the call's session uses
      // the owner resolved at start): no second mint.
      $apiRequestScope.set({ connectionId: 'conn-a', profile: 'alpha' })
      $voiceLiveStatus.set({ ...status('grok-live'), engines: { 'grok-live': { ...readyEngine, voice: 'eve' } } })
      const mints = () => sent.filter(request => request.path?.endsWith('/session'))
      prewarmVoiceLive({ connectionId: null, profile: null }, () => [])
      expect(mints()).toHaveLength(1)
      mints()[0].resolve({ ok: true, token: 'warm' })
      const taking = takeLiveGrant('grok-live', resolveOwnerNow({}), [])
      const grant = await Promise.race([taking, new Promise(resolve => setTimeout(() => resolve('minted again'), 50))])
      mints()
        .slice(1)
        .forEach(request => request.resolve({ ok: true, token: 'second' }))
      expect(grant).toMatchObject({ token: 'warm' })
      expect(mints()).toHaveLength(1)
      $apiRequestScope.set({ connectionId: null, profile: null })

      // A retained action (a notice button, a pending start) runs only while its composer is
      // mounted and still resolves to the agent it was made for, ambient and profile-only too.
      const ran: string[] = []
      const host = (owner: null | { connectionId: null | string; profile: null | string }, mounted = { on: true }) => ({
        mounted: () => mounted.on,
        owner: () => owner
      })
      const ambient = retainVoiceAction(host({ connectionId: null, profile: null }), () => ran.push('ambient'))
      const partial2 = retainVoiceAction(host({ connectionId: null, profile: 'bot' }), () => ran.push('partial'))
      const life = { on: true }
      const closed = retainVoiceAction(host(alpha, life), () => ran.push('closed'))
      let eligible = true
      const gated = retainVoiceAction(
        host(alpha),
        () => ran.push('gated'),
        () => eligible
      )
      $apiRequestScope.set({ connectionId: 'conn-z', profile: 'home' })
      life.on = false
      eligible = false
      ambient()
      partial2()
      closed()
      gated()
      eligible = true
      gated()
      expect(ran).toEqual(['gated'])
    } finally {
      release.forEach(drop => drop())
      viaTransport.on = false
      $apiRequestScope.set({ connectionId: null, profile: null })
      ;(globalThis as { window?: unknown }).window = previousWindow
      $voiceLiveOwnerStatuses.set({})
    }
  })
})

describe('engine selection helpers', () => {
  it('keeps Auto as the configured pick while the next call mounts the engine it resolved to', async () => {
    const pending = setVoiceChatMode('auto')

    await vi.waitFor(() => expect(fetches).toHaveLength(1))
    fetches[0].resolve(
      status('grok-live', {
        engines: {
          'gemini-live': {
            available: true,
            model: 'gemini-3.8-live',
            reason: null,
            source: null,
            voice: 'Aoede'
          },
          'gpt-live': {
            available: false,
            model: 'gpt-live-1',
            reason: 'no OpenAI API key',
            source: null,
            voice: 'marin'
          },
          'grok-live': {
            available: true,
            model: 'grok-voice-latest',
            reason: null,
            source: null,
            voice: 'eve'
          }
        },
        selected: 'auto'
      })
    )
    const result = await pending

    expect(requestAgent).toHaveBeenCalledWith('conn-a', 'work', 'config.set', {
      key: 'voice.voice_chat_mode',
      profile: 'work',
      value: 'auto'
    })
    expect(configuredVoiceChatMode(result)).toBe('auto')
    expect(selectedVoiceChatMode(result)).toBe('grok-live')
    expect(engineStatusFor(result, 'gpt-live')?.available).toBe(false)
    expect(engineStatusFor(result, 'gemini-live')?.available).toBe(true)
  })

  it('reads chained until the backend has answered', () => {
    expect(selectedVoiceChatMode(null)).toBe('chained')
    expect(configuredVoiceChatMode(null)).toBe('chained')
    expect(engineStatusFor(null, 'gpt-live')).toBeNull()
  })
})

describe('autoFallbackMode', () => {
  const ready = {
    available: true,
    model: '',
    reason: null,
    source: null,
    voice: ''
  }

  it('moves Auto onto the next engine that can start, GPT-Live on Nous credits included', () => {
    expect(
      autoFallbackMode(
        status('grok-live', {
          engines: { 'gpt-live': ready, 'grok-live': ready }
        }),
        ['grok-live']
      )
    ).toBe('gpt-live')
  })
})

describe('liveEngineToStart', () => {
  it('starts a chosen GPT-Live on an expired Nous login the call will refresh', () => {
    const refreshable = {
      available: true,
      credentials: { apiKey: false, nous: true, subscription: false },
      model: 'gpt-live-1.1',
      nousLogin: 'refresh' as const,
      reason: null,
      source: 'Nous subscription',
      voice: 'cedar'
    }

    expect(liveEngineToStart(status('gpt-live', { engines: { 'gpt-live': refreshable } }))).toBe('gpt-live')
  })

  it('falls back to Voice Chat for a chosen engine that cannot start', () => {
    const missing = { available: false, model: '', reason: 'no key', source: null, voice: '' }

    expect(liveEngineToStart(status('gpt-live', { engines: { 'gpt-live': missing } }))).toBeNull()
    expect(liveEngineToStart(status('chained'))).toBeNull()
  })
})

describe('signInForLiveEngine', () => {
  it('signs in the agent whose settings are open, then drops grants minted before the sign-in', async () => {
    clearGrants.mockClear()
    signInForLiveEngine('xai-oauth', { profile: 'research' })
    expect($desktopOnboarding.get()).toMatchObject({
      requested: true,
      targetScope: { profile: 'research' }
    })
    expect(clearGrants).not.toHaveBeenCalled()
    $desktopOnboarding.set({ ...$desktopOnboarding.get(), requested: false })
    expect(clearGrants).toHaveBeenCalledTimes(1)
    await drainFetches()
  })
})

describe('refreshVoiceLiveStatuses', () => {
  it('shares one fetch when a retained owner matches the resolved ambient owner', async () => {
    const prevScope = $apiRequestScope.get()
    $apiRequestScope.set({ connectionId: route.connectionId, profile: route.profile })
    const release = retainVoiceLiveOwner({ connectionId: route.connectionId, profile: route.profile })
    fetches.length = 0

    try {
      const pending = refreshVoiceLiveStatuses()
      expect(fetches).toHaveLength(1)
      fetches[0].resolve(status('grok-live'))
      await pending
      expect(voiceLiveStatusFor({ connectionId: route.connectionId, profile: route.profile })?.mode).toBe('grok-live')
      expect($voiceLiveStatus.get()?.mode).toBe('grok-live')
    } finally {
      release()
      $apiRequestScope.set(prevScope)
    }
  })

  it('keeps an untagged remote primary (null connectionId) separate from an explicit local owner', async () => {
    const prevScope = $apiRequestScope.get()
    const prevRoute = { ...route }
    route.connectionId = null as unknown as string
    route.profile = 'default'
    $apiRequestScope.set({ connectionId: null, profile: 'default' })
    const release = retainVoiceLiveOwner({ connectionId: 'local', profile: 'default' })
    fetches.length = 0

    try {
      const pending = refreshVoiceLiveStatuses()
      expect(fetches).toHaveLength(2)
      const localFetch = fetches.find(
        f => (f.scope as { connectionId?: unknown } | undefined)?.connectionId === 'local'
      )
      const ambientFetch = fetches.find(f => f !== localFetch)
      expect(localFetch).toBeDefined()
      expect(ambientFetch).toBeDefined()
      localFetch!.resolve(status('chained'))
      ambientFetch!.resolve(status('gpt-live'))
      await pending
      expect(voiceLiveStatusFor({ connectionId: 'local', profile: 'default' })?.mode).toBe('chained')
      expect($voiceLiveStatus.get()?.mode).toBe('gpt-live')
    } finally {
      release()
      route.connectionId = prevRoute.connectionId
      route.profile = prevRoute.profile
      $apiRequestScope.set(prevScope)
    }
  })
})
