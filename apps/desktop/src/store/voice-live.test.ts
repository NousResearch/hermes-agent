import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { VoiceLiveStatus } from '@/lib/voice-live'

const { fetches, request, requestAgent, route } = vi.hoisted(() => ({
  fetches: [] as Array<{
    fresh: boolean
    owner: unknown
    resolve: (status: null | VoiceLiveStatus) => void
  }>,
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
  VOICE_LIVE_KEY_ENV_VARS: ['GEMINI_LIVE_API_KEY', 'OPENAI_API_KEY'],
  fetchVoiceLiveStatus: (owner?: unknown, options?: { fresh?: boolean }) =>
    new Promise<null | VoiceLiveStatus>(resolve => {
      fetches.push({ fresh: Boolean(options?.fresh), owner, resolve })
    })
}))

const { setApiRequestConnection, setApiRequestProfile } = await import('@/api/client')

const {
  $speakerBargeIn,
  $voiceLiveCredentialEpochs,
  $voiceLiveStatus,
  noteVoiceLiveKeyWritten,
  refreshVoiceLiveStatus,
  resolveVoiceLiveOwner,
  selectedVoiceChatMode,
  setVoiceChatMode,
  speakerBargeInAllowed,
  voiceLiveOwnerKey
} = await import('./voice-live')

const ACTIVE = { connectionId: 'conn-a', profile: 'work' }

function epochOf(owner: { connectionId?: null | string; profile?: null | string }): number {
  return $voiceLiveCredentialEpochs.get()[voiceLiveOwnerKey(owner)] ?? 0
}

function status(mode: VoiceLiveStatus['mode'], engines: VoiceLiveStatus['engines'] = {}): VoiceLiveStatus {
  return { available: true, engines, mode, model: 'gpt-live-1', reason: null, voice: 'alloy' }
}

const GEMINI_ENGINE = { available: true, model: 'models/gemini-live', reason: null, voice: 'Puck' }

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
    expect(fetches[1].fresh).toBe(true)

    fetches[0].resolve(status('chained'))
    fetches[1].resolve(status('gpt-live'))

    expect((await pending)?.mode).toBe('gpt-live')
    expect($voiceLiveStatus.get()?.mode).toBe('gpt-live')
  })
})

describe('setVoiceChatMode for gemini-live', () => {
  it('writes the mode through the viewed profile', async () => {
    const pending = setVoiceChatMode('gemini-live')

    await vi.waitFor(() => expect(fetches).toHaveLength(1))
    fetches[0].resolve(null)
    await pending

    expect(requestAgent).toHaveBeenCalledWith('conn-a', 'work', 'config.set', {
      key: 'voice.voice_chat_mode',
      profile: 'work',
      value: 'gemini-live'
    })
  })
})

describe('setVoiceChatMode for an explicit owner', () => {
  const other = { connectionId: 'conn-b', profile: 'research' }

  it('writes the owner\'s config and leaves the active status alone', async () => {
    $voiceLiveStatus.set(status('chained'))
    const pending = setVoiceChatMode('gpt-live', other)

    await vi.waitFor(() => expect(fetches).toHaveLength(1))
    expect(requestAgent).toHaveBeenCalledWith('conn-b', 'research', 'config.set', {
      key: 'voice.voice_chat_mode',
      profile: 'research',
      value: 'gpt-live'
    })
    expect(fetches[0]).toMatchObject({ fresh: true, owner: other })
    fetches[0].resolve(status('gpt-live'))

    expect((await pending)?.mode).toBe('gpt-live')
    expect($voiceLiveStatus.get()?.mode).toBe('chained')
  })

  it('resolves the owner before the write, so a route switch mid-write cannot redirect the refresh', async () => {
    let release: () => void = () => {}

    requestAgent.mockImplementationOnce(() => new Promise<undefined>(resolve => (release = () => resolve(undefined))))
    const pending = setVoiceChatMode('gpt-live')

    route.profile = 'other'
    release()
    await vi.waitFor(() => expect(fetches).toHaveLength(1))

    expect(fetches[0].owner).toEqual(ACTIVE)
    fetches[0].resolve(status('gpt-live'))
    await pending
    // The viewed agent is now 'other'; the write's status must not repaint it.
    expect($voiceLiveStatus.get()).toBeNull()
  })
})

describe('selectedVoiceChatMode', () => {
  it('is chained until the backend answers', () => {
    expect(selectedVoiceChatMode(null)).toBe('chained')
  })

  it('selects gemini-live only when the backend reports that engine', () => {
    expect(selectedVoiceChatMode(status('gemini-live', { 'gemini-live': GEMINI_ENGINE }))).toBe('gemini-live')
    // A backend that predates Gemini Live cannot mint a session for it.
    expect(selectedVoiceChatMode(status('gemini-live'))).toBe('chained')
  })

  it('keeps gpt-live and chained as the backend resolved them', () => {
    expect(selectedVoiceChatMode(status('gpt-live'))).toBe('gpt-live')
    expect(selectedVoiceChatMode(status('chained', { 'gemini-live': GEMINI_ENGINE }))).toBe('chained')
  })

  it('reads the published status by default', () => {
    $voiceLiveStatus.set(status('gemini-live', { 'gemini-live': GEMINI_ENGINE }))

    expect(selectedVoiceChatMode()).toBe('gemini-live')
  })
})

describe('noteVoiceLiveKeyWritten', () => {
  const activeOwner = { connectionId: 'conn-a', profile: 'work' }

  it('strands an in-flight pre-change fetch and publishes the post-change status', async () => {
    const before = epochOf(activeOwner)
    const stale = refreshVoiceLiveStatus()
    const pending = noteVoiceLiveKeyWritten('GEMINI_LIVE_API_KEY', activeOwner)

    expect(fetches).toHaveLength(2)
    fetches[1].resolve(status('gemini-live', { 'gemini-live': GEMINI_ENGINE }))
    await pending
    // The pre-change answer (no key yet) lands late and must not win.
    fetches[0].resolve(status('chained'))
    await stale

    expect($voiceLiveStatus.get()?.engines['gemini-live']).toEqual(GEMINI_ENGINE)
    expect(epochOf(ACTIVE)).toBe(before + 1)
  })

  it('reads fresh so the post-write fetch never rejoins a pre-write GET', () => {
    void refreshVoiceLiveStatus()
    void noteVoiceLiveKeyWritten('OPENAI_API_KEY', activeOwner)

    expect(fetches.map(f => f.fresh)).toEqual([false, true])
  })

  it('re-reads only the written owner and leaves the active status alone for another agent', async () => {
    $voiceLiveStatus.set(status('chained'))
    const before = epochOf(ACTIVE)
    const other = { connectionId: 'conn-b', profile: 'research' }
    const otherBefore = epochOf(other)

    const pending = noteVoiceLiveKeyWritten('GEMINI_LIVE_API_KEY', other)

    expect(fetches).toHaveLength(1)
    expect(fetches[0]).toMatchObject({ fresh: true, owner: other })
    fetches[0].resolve(status('gemini-live', { 'gemini-live': GEMINI_ENGINE }))
    await pending

    expect($voiceLiveStatus.get()?.mode).toBe('chained')
    expect(epochOf(other)).toBe(otherBefore + 1)
    expect(epochOf(ACTIVE)).toBe(before)
  })

  it('does not strand an in-flight read of the active owner when another agent is written', async () => {
    const active = refreshVoiceLiveStatus()

    void noteVoiceLiveKeyWritten('GEMINI_LIVE_API_KEY', { connectionId: 'conn-b', profile: 'research' })
    fetches[0].resolve(status('gpt-live'))
    await active

    expect($voiceLiveStatus.get()?.mode).toBe('gpt-live')
  })

  it('keeps the owner it was given when the active route switches before the read', () => {
    void noteVoiceLiveKeyWritten('GEMINI_LIVE_API_KEY', ACTIVE)
    route.profile = 'other'
    void noteVoiceLiveKeyWritten('GEMINI_LIVE_API_KEY', ACTIVE)

    expect(fetches.map(f => f.owner)).toEqual([ACTIVE, ACTIVE])
  })

  it('treats an owner with missing halves as the active route', () => {
    void noteVoiceLiveKeyWritten('GEMINI_LIVE_API_KEY', { profile: 'work' })

    expect(fetches).toHaveLength(1)
    expect(fetches[0].owner).toEqual(ACTIVE)
  })

  it('ignores keys that do not decide live-engine availability', async () => {
    const before = epochOf(activeOwner)

    await noteVoiceLiveKeyWritten('ELEVENLABS_API_KEY', activeOwner)

    expect(fetches).toHaveLength(0)
    expect(epochOf(ACTIVE)).toBe(before)
  })
})

describe('speakerBargeInAllowed', () => {
  it('honours an explicit choice over the device default', () => {
    expect(speakerBargeInAllowed(true)).toBe(true)
    expect(speakerBargeInAllowed(false)).toBe(false)
  })

  it('reads the persisted preference by default', () => {
    $speakerBargeIn.set(false)

    expect(speakerBargeInAllowed()).toBe(false)

    $speakerBargeIn.set(null)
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

describe('resolveVoiceLiveOwner', () => {
  afterEach(() => {
    setApiRequestConnection(null)
    setApiRequestProfile(null)
  })

  it('names the effective REST target (ambient request scope), not the socket launch route', () => {
    setApiRequestConnection('conn-rest')
    setApiRequestProfile('venture')

    expect(resolveVoiceLiveOwner()).toEqual({ connectionId: 'conn-rest', profile: 'venture' })
    expect(resolveVoiceLiveOwner('ops')).toEqual({ connectionId: 'conn-rest', profile: 'ops' })
    expect(resolveVoiceLiveOwner({ connectionId: 'conn-x', profile: 'ops' })).toEqual({
      connectionId: 'conn-x',
      profile: 'ops'
    })
  })

  it('falls back to the active route only when no request scope is set', () => {
    expect(resolveVoiceLiveOwner()).toEqual(ACTIVE)
  })

})

describe('writes while another profile is displayed', () => {
  afterEach(() => {
    setApiRequestConnection(null)
    setApiRequestProfile(null)
  })

  it('keys the active slot by the displayed REST owner, so writing the launch profile neither refreshes nor strands it', async () => {
    setApiRequestConnection('conn-a')
    setApiRequestProfile('venture')

    const displayed = refreshVoiceLiveStatus()
    const written = noteVoiceLiveKeyWritten('GEMINI_LIVE_API_KEY', { connectionId: 'conn-a', profile: 'work' })

    expect(fetches.map(f => f.owner)).toEqual([
      { connectionId: 'conn-a', profile: 'venture' },
      { connectionId: 'conn-a', profile: 'work' }
    ])

    fetches[1].resolve(status('gpt-live'))
    await written
    expect($voiceLiveStatus.get()).toBeNull()

    fetches[0].resolve(status('chained'))
    await displayed

    expect($voiceLiveStatus.get()?.mode).toBe('chained')
  })

  it('publishes a write to the displayed owner, read with that exact owner', async () => {
    setApiRequestProfile('venture')

    const written = noteVoiceLiveKeyWritten('GEMINI_LIVE_API_KEY', { connectionId: 'conn-a', profile: 'venture' })

    expect(fetches.map(f => [f.owner, f.fresh])).toEqual([[{ connectionId: 'conn-a', profile: 'venture' }, true]])
    fetches[0].resolve(status('gpt-live'))
    await written

    expect($voiceLiveStatus.get()?.mode).toBe('gpt-live')
  })
})
