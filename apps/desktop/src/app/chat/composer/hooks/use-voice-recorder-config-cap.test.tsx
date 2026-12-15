import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection, setApiRequestProfile } from '@/api/client'
import { syncSttLease } from '@/lib/stt-lease'

import type { MicRecorderOptions, MicRecording } from './use-mic-recorder'
import { useVoiceRecorder } from './use-voice-recorder'

// #154537: tiles must honour their own config, including Bot tiles that stay
// visible while the foreground profile (or connection) changes.
let recording = false
let micOptions: MicRecorderOptions | undefined
let scope: { connectionId?: string; profile?: string } = {}
let gateway = 0
const api = vi.fn()

const micHandle = {
  cancel: vi.fn(),
  start: vi.fn(async (options: MicRecorderOptions) => {
    micOptions = options
    recording = true
  }),
  stop: vi.fn<() => Promise<MicRecording | null>>(async () => {
    recording = false

    return null
  })
}

vi.mock('./use-mic-recorder', () => ({
  useMicRecorder: () => ({
    handle: micHandle,
    levelStore: { get: () => 0, listen: () => () => {}, subscribe: () => () => {} },
    get recording() {
      return recording
    }
  })
}))

vi.mock('@/lib/stt-lease', () => ({
  syncSttLease: vi.fn(async () => undefined),
  VOICE_INPUT_LEASE: 'desktop:voice-input:test'
}))

vi.mock('@/lib/voice-client-direct', () => ({ fetchVoiceClientConfigFor: vi.fn().mockResolvedValue(null) }))
vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))

vi.mock(import('@/store/desktop-metrics'), async importOriginal => ({
  ...(await importOriginal()),
  recordFeatureUse: vi.fn()
}))

vi.mock('@/i18n', () => ({
  useI18n: () => ({ t: { notifications: { voice: {} } } })
}))

vi.mock('../scope', () => ({ useComposerScope: () => scope }))

const voiceConfig = (seconds: unknown) => ({ voice: { max_recording_seconds: seconds } })

describe('dictation cap from voice.max_recording_seconds', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    recording = false
    micOptions = undefined
    scope = {}
    // A fresh owner per test: the last known cap is remembered per owner.
    gateway += 1
    setApiRequestConnection(`gateway-${gateway}`)
    setApiRequestProfile('default')
    micHandle.start.mockClear()
    micHandle.stop.mockClear()
    vi.mocked(syncSttLease).mockClear()
    api.mockReset()
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api } })
  })

  afterEach(() => {
    cleanup()
    setApiRequestConnection(null)
    setApiRequestProfile(null)
    Reflect.deleteProperty(window, 'hermesDesktop')
    vi.useRealTimers()
  })

  function mountRecorder() {
    return renderHook(() =>
      useVoiceRecorder({
        focusInput: () => undefined,
        onTranscribeAudio: async () => '',
        onTranscript: () => undefined
      })
    )
  }

  async function dictate(recorder: ReturnType<typeof mountRecorder>) {
    await act(async () => {
      recorder.result.current.dictate()
    })
  }

  async function startRecorder() {
    const recorder = mountRecorder()

    await dictate(recorder)
    expect(micHandle.start).toHaveBeenCalledTimes(1)

    return recorder
  }

  async function advance(ms: number) {
    await act(async () => {
      await vi.advanceTimersByTimeAsync(ms)
    })
  }

  // The cap is checked on the recorder's 250 ms tick.
  async function expectCap(seconds: number) {
    await advance(seconds * 1000 - 1)
    expect(micHandle.stop).not.toHaveBeenCalled()
    await advance(250)
    expect(micHandle.stop).toHaveBeenCalledTimes(1)
  }

  // One finished take from this owner, so its cap is known.
  async function finishTake(seconds: number) {
    api.mockResolvedValue(voiceConfig(seconds))
    const recorder = await startRecorder()

    await dictate(recorder)
    expect(micHandle.stop).toHaveBeenCalledTimes(1)
    micHandle.start.mockClear()
    micHandle.stop.mockClear()

    return recorder
  }

  it('a composer without an explicit owner uses the ambient owner at mic-open', async () => {
    api.mockResolvedValue(voiceConfig(600))
    await startRecorder()
    await expectCap(600)
    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({ connectionId: `gateway-${gateway}`, path: '/api/config', profile: 'default' })
    )
  })

  it.each([
    { foreground: 600, owner: 120 },
    { foreground: 120, owner: 600 }
  ])('uses the tile owner cap ($owner), not the foreground cap ($foreground)', async ({ foreground, owner }) => {
    scope = { connectionId: 'bot-gateway', profile: `bot-owner-${gateway}` }
    api.mockImplementation(async (request: { connectionId?: string; profile?: string }) =>
      voiceConfig(request.connectionId === 'bot-gateway' && request.profile === scope.profile ? owner : foreground)
    )
    const tileProfile = scope.profile
    const recorder = await startRecorder()

    // Neither a foreground switch nor a scope rerender can retarget this take.
    setApiRequestConnection('gateway-b')
    setApiRequestProfile('other-profile')
    scope = { connectionId: 'gateway-b', profile: 'other-profile' }
    recorder.rerender()
    await expectCap(owner)
    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({ connectionId: 'bot-gateway', path: '/api/config', profile: tileProfile })
    )
  })

  it.each([
    { value: undefined, seconds: 120 },
    { value: false, seconds: 120 },
    { value: Number.NaN, seconds: 120 },
    { value: 900, seconds: 900 },
    { value: 1.9, seconds: 1 }
  ])('defaults or truncates an owner cap of $value to $seconds seconds', async ({ value, seconds }) => {
    api.mockResolvedValue(voiceConfig(value))
    await startRecorder()
    await expectCap(seconds)
  })

  it('a cap beyond the browser timer limit (30 days) does not stop the take early', async () => {
    api.mockResolvedValue(voiceConfig(30 * 24 * 3600))
    await startRecorder()
    await advance(3_600_000)
    expect(micHandle.stop).not.toHaveBeenCalled()
  })

  it('opens the mic without waiting for the owner config, then applies its cap', async () => {
    const config = Promise.withResolvers<Record<string, unknown>>()

    api.mockReturnValue(config.promise)
    await startRecorder()

    // The owner has not answered 30 s in: the take is already recording.
    await advance(30_000)
    await act(async () => {
      config.resolve(voiceConfig(600))
    })

    // The cap counts from mic-open, not from the late answer.
    await expectCap(570)
  })

  it('a late owner config does not restart a take that already stopped', async () => {
    const config = Promise.withResolvers<Record<string, unknown>>()

    api.mockReturnValue(config.promise)
    const recorder = await startRecorder()

    await dictate(recorder)
    expect(micHandle.stop).toHaveBeenCalledTimes(1)

    await act(async () => {
      config.resolve(voiceConfig(600))
    })
    await advance(601_000)
    expect(micHandle.stop).toHaveBeenCalledTimes(1)
  })

  it.each([0, -5])('an owner cap of %s means no cap: the take runs until the user stops it', async value => {
    api.mockResolvedValue(voiceConfig(value))
    await startRecorder()
    await advance(3_600_000)
    expect(micHandle.stop).not.toHaveBeenCalled()
  })

  it('uses the default when the owner config is unavailable and no cap is known', async () => {
    api.mockRejectedValue(new Error('offline'))
    await startRecorder()
    await expectCap(120)
  })

  it('a failed read keeps the owner\'s last known 900 s cap', async () => {
    const recorder = await finishTake(900)

    api.mockRejectedValue(new Error('offline'))
    await dictate(recorder)
    expect(micHandle.start).toHaveBeenCalledTimes(1)
    await expectCap(900)
  })

  it('a failed read keeps the owner\'s last known "no limit"', async () => {
    const recorder = await finishTake(0)

    api.mockRejectedValue(new Error('offline'))
    await dictate(recorder)
    expect(micHandle.start).toHaveBeenCalledTimes(1)
    await advance(3_600_000)
    expect(micHandle.stop).not.toHaveBeenCalled()
  })

  it('a mic error mid-take with no cap returns to idle, releases the lease and can start again', async () => {
    api.mockResolvedValue(voiceConfig(0))
    const recorder = await startRecorder()

    expect(recorder.result.current.voiceStatus).toBe('recording')

    // useMicRecorder tore the mic down itself (MediaRecorder onerror).
    await act(async () => {
      recording = false
      micOptions?.onError?.(new Error('device lost'))
    })
    expect(recorder.result.current.voiceStatus).toBe('idle')
    expect(syncSttLease).toHaveBeenLastCalledWith('desktop:voice-input:test', false, expect.anything())

    await dictate(recorder)
    expect(micHandle.start).toHaveBeenCalledTimes(2)
    expect(recorder.result.current.voiceStatus).toBe('recording')
  })
})
