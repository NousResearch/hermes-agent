import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { VoiceLiveStatus } from '@/lib/voice-live'
import type * as GrantModule from '@/lib/voice-live-grant'

const { fetches, request, requestAgent, route } = vi.hoisted(() => ({
  fetches: [] as Array<{ resolve: (status: null | VoiceLiveStatus) => void }>,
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

vi.mock('@/lib/voice-live', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  fetchVoiceLiveStatus: () =>
    new Promise<null | VoiceLiveStatus>(resolve => {
      fetches.push({ resolve })
    })
}))

const clearGrants = vi.hoisted(() => vi.fn())

vi.mock('@/lib/voice-live-grant', async importOriginal => {
  const real = await importOriginal<typeof GrantModule>()

  return {
    ...real,
    clearLiveGrants: () => (clearGrants(), real.clearLiveGrants())
  }
})

const { $desktopOnboarding } = await import('@/store/onboarding')

const {
  $voiceLiveStatus,
  autoFallbackMode,
  liveCredentialsChanged,
  liveEngineToStart,
  configuredVoiceChatMode,
  engineStatusFor,
  refreshVoiceLiveStatus,
  selectedVoiceChatMode,
  setVoiceChatMode,
  signInForLiveEngine
} = await import('./voice-live')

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
  it('drops prepared grants and ignores a late status from before a key was saved', async () => {
    clearGrants.mockClear()
    const before = refreshVoiceLiveStatus()
    liveCredentialsChanged()
    expect(clearGrants).toHaveBeenCalledOnce()
    expect(fetches).toHaveLength(2)
    fetches[1].resolve(status('elevenlabs-live'))
    fetches[0].resolve(status('chained'))
    await before
    expect($voiceLiveStatus.get()?.mode).toBe('elevenlabs-live')
  })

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

  it.each(['fish-live', 'elevenlabs-live'] as const)('keeps %s opt-in after Auto exhausts its choices', mode => {
    const engines = { 'grok-live': ready, [mode]: ready }

    expect(autoFallbackMode(status('grok-live', { engines, selected: 'auto' }), ['grok-live'])).toBe('chained')
    expect(liveEngineToStart(status(mode, { engines }))).toBe(mode)
  })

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
