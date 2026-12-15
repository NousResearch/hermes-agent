import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { BUNDLED_LOCALES, TRANSLATIONS } from '@/i18n'

import {
  deriveMeetingAudioReadiness,
  type MicCheckState,
  micStateForError,
  startMicLevelCheck
} from './audio-readiness'
import { syntheticMedia } from './audio-readiness-test-media'

const heard = { state: 'heard' as const, peak: 0.3 }

describe('deriveMeetingAudioReadiness', () => {
  it('never marks an online call ready from the mic alone', () => {
    for (const system of [undefined, { state: 'unavailable' as const }, { state: 'denied' as const }]) {
      const r = deriveMeetingAudioReadiness({ mode: 'online', mic: heard, system, micOnlyConfirmed: true })
      expect(r.overall).toBe('remote-audio-unavailable')
      expect(r.canStart).toBe(false)
      expect(r.micOnlyConfirmed).toBe(false)
    }

    const verified = deriveMeetingAudioReadiness({
      mode: 'online',
      mic: heard,
      system: { state: 'verified', routeLabel: 'Meeting Overlay' },
      micOnlyConfirmed: false
    })
    expect(verified).toMatchObject({ overall: 'ready', canStart: true, system: { routeLabel: 'Meeting Overlay' } })
  })

  it('lets in-person notes start mic-only only after explicit confirmation', () => {
    const base = { mode: 'in-person' as const, mic: heard }
    expect(deriveMeetingAudioReadiness({ ...base, micOnlyConfirmed: false }).overall).toBe('needs-confirmation')
    expect(deriveMeetingAudioReadiness({ ...base, micOnlyConfirmed: true })).toMatchObject({
      overall: 'ready',
      canStart: true,
      system: { state: 'unknown' }
    })
  })

  it('keeps mic failures, untested and running checks out of ready', () => {
    const cases: [MicCheckState, string][] = [
      ['idle', 'needs-mic-check'],
      ['silent', 'needs-mic-check'],
      ['permission-timeout', 'needs-mic-check'],
      ['interrupted', 'needs-mic-check'],
      ['requesting', 'checking'],
      ['measuring', 'checking'],
      ['denied', 'mic-unavailable'],
      ['no-device', 'mic-unavailable'],
      ['in-use', 'mic-unavailable']
    ]

    for (const [state, overall] of cases) {
      const r = deriveMeetingAudioReadiness({
        mode: 'in-person',
        mic: { state, peak: 0 },
        micOnlyConfirmed: true
      })
      expect([state, r.overall, r.canStart]).toEqual([state, overall, false])
    }
  })

  it('maps getUserMedia errors to source states', () => {
    expect(micStateForError({ name: 'NotAllowedError' })).toBe('denied')
    expect(micStateForError({ name: 'NotFoundError' })).toBe('no-device')
    expect(micStateForError({ name: 'NotReadableError' })).toBe('in-use')
    expect(micStateForError(new Error('boom'))).toBe('error')
  })
})

describe('startMicLevelCheck (synthetic streams)', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    // Nothing in the check may record: a MediaRecorder construction fails the test.
    vi.stubGlobal(
      'MediaRecorder',
      vi.fn(() => {
        throw new Error('readiness check must not record')
      })
    )
  })

  afterEach(() => {
    vi.useRealTimers()
    vi.unstubAllGlobals()
  })

  function run(amplitude: number, extra: { permissionTimeoutMs?: number } = {}) {
    const rig = syntheticMedia(amplitude)
    const states: MicCheckState[] = []
    const check = startMicLevelCheck({
      media: rig.media,
      durationMs: 1_000,
      onState: state => states.push(state),
      ...extra
    })

    return { ...rig, states, check }
  }

  it('reports heard for a loud stream, then releases the track and context', async () => {
    const { grant, states, track, contexts, check } = run(0.2)
    grant()
    await vi.advanceTimersByTimeAsync(1_100)
    await check.done
    expect(states).toEqual(['requesting', 'measuring', 'heard'])
    expect(track.stop).toHaveBeenCalled()
    expect(contexts).toEqual([{ closed: true }])
    expect(MediaRecorder).not.toHaveBeenCalled()
  })

  it('reports silent for a quiet stream', async () => {
    const { grant, states, track } = run(0.001)
    grant()
    await vi.advanceTimersByTimeAsync(1_100)
    expect(states.at(-1)).toBe('silent')
    expect(track.stop).toHaveBeenCalled()
  })

  it('times out an unanswered prompt and stops a late grant without reporting', async () => {
    const { grant, states, track, contexts } = run(0.2, { permissionTimeoutMs: 500 })
    await vi.advanceTimersByTimeAsync(600)
    expect(states).toEqual(['requesting', 'permission-timeout'])

    grant()
    await vi.advanceTimersByTimeAsync(2_000)
    expect(track.stop).toHaveBeenCalled()
    expect(contexts).toEqual([])
    expect(states).toEqual(['requesting', 'permission-timeout'])
  })

  it('aborts mid-measure and when the OS ends the track', async () => {
    const a = run(0.2)
    a.grant()
    await vi.advanceTimersByTimeAsync(100)
    a.check.abort()
    expect(a.states.at(-1)).toBe('interrupted')
    expect(a.track.stop).toHaveBeenCalled()
    expect(a.contexts).toEqual([{ closed: true }])

    const b = run(0.2)
    b.grant()
    await vi.advanceTimersByTimeAsync(100)
    b.track.end()
    expect(b.states.at(-1)).toBe('interrupted')
    expect(b.contexts).toEqual([{ closed: true }])
  })

  it('reports permission denial', async () => {
    const { deny, states } = run(0.2)
    deny('NotAllowedError')
    await vi.advanceTimersByTimeAsync(0)
    expect(states).toEqual(['requesting', 'denied'])
  })
})

describe('meetingAudioReadiness catalogs', () => {
  const CORE = ['en', 'de', 'es', 'fr', 'ja', 'ar', 'ru', 'zh', 'zh-hant'] as const
  const english = new Map(Object.entries(TRANSLATIONS.en.meetingAudioReadiness))
  const keys = [...english.keys()]

  it('translates every key in all nine core locales', () => {
    expect(keys.length).toBeGreaterThan(0)

    for (const locale of CORE) {
      expect(BUNDLED_LOCALES).toContain(locale)
      const copy = new Map(Object.entries(TRANSLATIONS[locale].meetingAudioReadiness))

      for (const key of keys) {
        const value = copy.get(key)
        expect(typeof value === 'string' && value.trim() !== '', `${locale}.${key}`).toBe(true)

        // A full translation, not the English fallback leaking through the override merge.
        if (locale !== 'en') {
          expect(value, `${locale}.${key}`).not.toBe(english.get(key))
        }
      }
    }
  })
})
