import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { VoiceLiveStatus } from '@/lib/voice-live'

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

vi.mock('@/lib/voice-live', () => ({
  fetchVoiceLiveStatus: () =>
    new Promise<null | VoiceLiveStatus>(resolve => {
      fetches.push({ resolve })
    })
}))

const { $voiceLiveStatus, isLiveVoiceMode, providerStatusFor, refreshVoiceLiveStatus, selectedVoiceChatMode, setVoiceChatMode } = await import('./voice-live')

function status(mode: VoiceLiveStatus['mode']): VoiceLiveStatus {
  return { available: true, mode, model: 'gemini-3.1-flash-live-preview', reason: null, voice: 'Aoede' }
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
    const pending = setVoiceChatMode('gemini-live')

    await vi.waitFor(() => expect(fetches).toHaveLength(1))
    fetches[0].resolve(null)
    await pending

    // `config.set` is profile-scoped on the backend: an unscoped write on the
    // shared-primary route edits the LAUNCH profile's config.yaml (#125969 class).
    expect(requestAgent).toHaveBeenCalledWith('conn-a', 'work', 'config.set', {
      key: 'voice.voice_chat_mode',
      profile: 'work',
      value: 'gemini-live'
    })
  })

  it('re-reads the status after the write instead of joining a pre-write fetch', async () => {
    void refreshVoiceLiveStatus()
    const pending = setVoiceChatMode('gemini-live')

    // Let the mocked config.set settle so the post-write re-read is issued.
    await new Promise(resolve => setTimeout(resolve, 0))
    expect(fetches).toHaveLength(2)

    fetches[0].resolve(status('chained'))
    fetches[1].resolve(status('gemini-live'))

    expect((await pending)?.mode).toBe('gemini-live')
    expect($voiceLiveStatus.get()?.mode).toBe('gemini-live')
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
    fetches[0].resolve(status('gemini-live'))
    await previous

    expect($voiceLiveStatus.get()?.mode).toBe('chained')
  })

  it('shares one fetch between callers on the same scope', async () => {
    const first = refreshVoiceLiveStatus()
    const second = refreshVoiceLiveStatus()

    expect(fetches).toHaveLength(1)
    fetches[0].resolve(status('gemini-live'))

    expect(await first).toEqual(await second)
    expect($voiceLiveStatus.get()?.mode).toBe('gemini-live')
  })
})

describe('gemini-live mode helpers', () => {
  it('supports selecting and writing gemini-live mode', async () => {
    const pending = setVoiceChatMode('gemini-live')

    await vi.waitFor(() => expect(fetches).toHaveLength(1))
    fetches[0].resolve({
      available: true,
      gemini_live: { available: true, model: 'gemini-3.1-flash-live-preview', reason: null, voice: 'Aoede' },
      mode: 'gemini-live',
      model: 'gemini-3.1-flash-live-preview',
      reason: null,
      voice: 'Aoede'
    })
    const result = await pending

    expect(requestAgent).toHaveBeenCalledWith('conn-a', 'work', 'config.set', {
      key: 'voice.voice_chat_mode',
      profile: 'work',
      value: 'gemini-live'
    })
    expect(selectedVoiceChatMode(result)).toBe('gemini-live')
    expect(isLiveVoiceMode('gemini-live')).toBe(true)
    expect(isLiveVoiceMode('chained')).toBe(false)
    expect(providerStatusFor(result, 'gemini-live')?.available).toBe(true)
  })

  it('maps the legacy gpt-live backend value to gemini-live', () => {
    const legacy = { ...status('chained'), mode: 'gpt-live' } as unknown as VoiceLiveStatus

    expect(selectedVoiceChatMode(legacy)).toBe('gemini-live')
  })

  it('falls back to top-level fields for backends that omit gemini_live, and null otherwise', () => {
    expect(providerStatusFor(status('gemini-live'), 'gemini-live')?.available).toBe(true)
    expect(providerStatusFor(status('chained'), 'gemini-live')).toBeNull()
  })
})
