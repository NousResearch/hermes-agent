// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection, setApiRequestProfile } from '@/hermes'

import { fetchVoiceLiveStatus, liveEngineStatus } from './voice-live'

// The status probe is the single source for which engines the picker offers: a
// backend that predates Gemini Live omits `engines`, and its legacy top-level
// fields describe GPT-Live only.

const GPT_LIVE = { available: true, model: 'gpt-live-1', reason: null, voice: 'marin' }

const GEMINI_LIVE = {
  available: false,
  model: 'gemini-4-live',
  reason: 'No Gemini API key',
  thinking_level: 'low',
  voice: 'Kore'
}

function installApi(payload: Record<string, unknown>) {
  const api = vi.fn(async (_request: unknown) => payload)

  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api } })

  return api
}

afterEach(() => {
  setApiRequestConnection(null)
  setApiRequestProfile(null)
  Reflect.deleteProperty(window, 'hermesDesktop')
})

describe('fetchVoiceLiveStatus', () => {
  it('offers only GPT-Live from the legacy fields when the backend has no engines block', async () => {
    installApi({ mode: 'gpt-live', ok: true, ...GPT_LIVE })

    const status = await fetchVoiceLiveStatus()

    expect(status?.mode).toBe('gpt-live')
    expect(status?.engines).toEqual({
      'gpt-live': { available: true, model: 'gpt-live-1', reason: null, voice: 'marin' }
    })
    expect(liveEngineStatus(status, 'gemini-live')).toBeNull()
  })

  it('reports both engines, each with its own availability, when the backend offers them', async () => {
    installApi({
      mode: 'chained',
      ok: true,
      ...GPT_LIVE,
      engines: { 'gemini-live': GEMINI_LIVE, 'gpt-live': GPT_LIVE }
    })

    const status = await fetchVoiceLiveStatus()

    expect(status?.mode).toBe('chained')
    expect(liveEngineStatus(status, 'gpt-live')).toEqual({
      available: true,
      model: 'gpt-live-1',
      reason: null,
      voice: 'marin'
    })
    expect(liveEngineStatus(status, 'gemini-live')).toEqual({
      available: false,
      model: 'gemini-4-live',
      reason: 'No Gemini API key',
      thinkingLevel: 'low',
      voice: 'Kore'
    })
  })

  it('parses the gemini-live mode', async () => {
    installApi({
      mode: 'gemini-live',
      ok: true,
      ...GPT_LIVE,
      engines: { 'gemini-live': { ...GEMINI_LIVE, available: true, reason: null }, 'gpt-live': GPT_LIVE }
    })

    const status = await fetchVoiceLiveStatus()

    expect(status?.mode).toBe('gemini-live')
    expect(liveEngineStatus(status, 'gemini-live')?.available).toBe(true)
  })

  it('treats an unknown mode as chained and a failed probe as no status', async () => {
    installApi({ mode: 'something-new', ok: true, ...GPT_LIVE })
    expect((await fetchVoiceLiveStatus())?.mode).toBe('chained')

    installApi({ ok: false })
    expect(await fetchVoiceLiveStatus()).toBeNull()

    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { api: vi.fn(async () => Promise.reject(new Error('404'))) }
    })
    expect(await fetchVoiceLiveStatus()).toBeNull()
  })

  it('probes the chat owner (connection, profile) ahead of the active scope', async () => {
    const api = installApi({ mode: 'chained', ok: true, ...GPT_LIVE })
    setApiRequestConnection('gw-active')
    setApiRequestProfile('research')

    await fetchVoiceLiveStatus({ connectionId: 'gw-bots', profile: 'bot-adam' })

    const owned = api.mock.calls[0][0] as { connectionId?: string; path: string; priority?: string; profile?: string }

    expect(owned.path).toBe('/api/audio/voice-live/status')
    expect(owned.profile).toBe('bot-adam')
    expect(owned.connectionId).toBe('gw-bots')
    expect(owned.priority).toBe('foreground')

    // Without an owner the active scope rides along untagged, as before.
    await fetchVoiceLiveStatus()

    const plain = api.mock.calls[1][0] as { connectionId?: string; priority?: string; profile?: string }

    expect(plain.profile).toBe('research')
    expect(plain.connectionId).toBe('gw-active')
    expect(plain.priority).toBeUndefined()
  })
})

describe('liveEngineStatus', () => {
  it('is null without a status or for an engine the backend does not offer', () => {
    expect(liveEngineStatus(null, 'gpt-live')).toBeNull()
    expect(
      liveEngineStatus(
        { available: true, engines: {}, mode: 'chained', model: '', reason: null, voice: '' },
        'gemini-live'
      )
    ).toBeNull()
  })
})
