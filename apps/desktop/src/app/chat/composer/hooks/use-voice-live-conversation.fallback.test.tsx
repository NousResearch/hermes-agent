// @vitest-environment jsdom
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { type LiveEngineMode, parseVoiceLiveStatus, type VoiceLiveStatus } from '@/lib/voice-live'
import { notifyError } from '@/store/notifications'
import { autoFallbackMode } from '@/store/voice-live'

import { useVoiceLiveConversation } from './use-voice-live-conversation'

// Auto picks an engine because a credential is present, not because the vendor accepts it. When
// that session is refused, the conversation must move on to the next engine (or chained) instead
// of ending on "Could not start voice session"; a chosen engine still fails loudly.

const engines = vi.hoisted(() => ({ refused: new Set<string>(), started: [] as string[] }))

vi.mock('@/lib/voice-live-engines', () => {
  const engine = (mode: string) => ({
    create: () => ({
      close: vi.fn(),
      setMuted: vi.fn(),
      start: async () => {
        engines.started.push(mode)

        if (engines.refused.has(mode)) {
          throw new Error(`${mode} session creation failed (401)`)
        }
      }
    })
  })

  return {
    LIVE_ENGINES: {
      'gemini-live': engine('gemini-live'),
      'gpt-live': engine('gpt-live'),
      'grok-live': engine('grok-live')
    }
  }
})

vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))

afterEach(() => {
  cleanup()
  engines.refused.clear()
  engines.started.length = 0
  vi.mocked(notifyError).mockClear()
})

const ready = { available: true, model: '', reason: null, source: null, voice: '' }

const STATUS: VoiceLiveStatus = {
  ...ready,
  engines: { 'gemini-live': ready, 'gpt-live': { ...ready, available: false }, 'grok-live': ready },
  greeting: false,
  mode: 'grok-live',
  selected: 'auto'
}

function mountLive(mode: LiveEngineMode, onStartFailed: (error: unknown, mode: LiveEngineMode) => boolean) {
  const onFatalError = vi.fn()

  const hook = renderHook(
    ({ engine }) =>
      useVoiceLiveConversation({
        busy: false,
        consumePendingResponse: vi.fn(),
        enabled: true,
        mode: engine,
        onFatalError,
        onStartFailed,
        onSubmit: vi.fn(),
        pendingResponse: () => null,
        seedHistory: () => []
      }),
    { initialProps: { engine: mode } }
  )

  return { hook, onFatalError }
}

describe('useVoiceLiveConversation — Auto falls back when an engine refuses', () => {
  it('offers screen sharing only after Gemini connects and withdraws it on hangup', async () => {
    const { hook } = mountLive('gemini-live', () => false)
    expect(hook.result.current.geminiConnected).toBe(false)
    await act(async () => { await hook.result.current.start() })
    expect(hook.result.current.geminiConnected).toBe(true)
    await act(async () => { await hook.result.current.end() })
    expect(hook.result.current.geminiConnected).toBe(false)

    const other = mountLive('grok-live', () => false)
    await act(async () => { await other.hook.result.current.start() })
    expect(other.hook.result.current.geminiConnected).toBe(false)
  })

  it('moves the call to the next engine with a credential and reports no start failure', async () => {
    engines.refused.add('grok-live')
    const refused: LiveEngineMode[] = []
    let rerender: (props: { engine: LiveEngineMode }) => void = () => undefined

    const live = mountLive('grok-live', (_error, mode) => {
      refused.push(mode)
      const next = autoFallbackMode(STATUS, refused)
      expect(next).toBe('gemini-live')
      rerender({ engine: next as LiveEngineMode })

      return true
    })

    rerender = live.hook.rerender

    await act(async () => {
      await live.hook.result.current.start()
    })

    await waitFor(() => expect(engines.started).toEqual(['grok-live', 'gemini-live']))
    expect(notifyError).not.toHaveBeenCalled()
    expect(live.onFatalError).not.toHaveBeenCalled()
    // Every engine with a credential refused: Auto ends on chained, never on a dead call.
    expect(autoFallbackMode(STATUS, ['grok-live', 'gemini-live'])).toBe('chained')
  })

  it('retries only the backend Auto candidates, and never ElevenLabs on an older gateway', () => {
    const status = parseVoiceLiveStatus({ ...STATUS, auto_candidates: ['grok-live'] })

    expect(autoFallbackMode(status, ['grok-live'])).toBe('chained')
    expect(autoFallbackMode(parseVoiceLiveStatus({ ...STATUS, auto_candidates: [] }), [])).toBe('chained')

    const legacy = parseVoiceLiveStatus({ ...STATUS, engines: { ...STATUS.engines, 'elevenlabs-live': ready } })

    expect(autoFallbackMode(legacy, ['grok-live', 'gemini-live'])).toBe('chained')
  })

  it('still fails loudly for an engine the user chose', async () => {
    engines.refused.add('grok-live')
    const live = mountLive('grok-live', () => false)

    await act(async () => {
      await live.hook.result.current.start()
    })

    await waitFor(() => expect(live.onFatalError).toHaveBeenCalledTimes(1))
    expect(vi.mocked(notifyError).mock.calls[0][0]).toEqual(new Error('grok-live session creation failed (401)'))
    expect(engines.started).toEqual(['grok-live'])
  })
})
