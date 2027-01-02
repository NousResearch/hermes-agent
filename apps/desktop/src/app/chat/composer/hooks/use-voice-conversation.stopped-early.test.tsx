// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { speakText } from '@/hermes'
import { I18nProvider } from '@/i18n'
import { fakeGainParam } from '@/lib/pcm-player.fixture'
import { playSpeechText, stopVoicePlayback } from '@/lib/voice-playback'

import { VoicePlaybackActivity } from '../voice-activity'

import { useVoiceConversation } from './use-voice-conversation'

const HELD = 'Tomorrow will be sunny and mild.'
const NEXT = 'Sunday brings light rain in the morning.'
const OTHER = 'Should Hermes go ahead with that?'

const requested = vi.hoisted(() => [] as string[])

vi.mock('@/lib/voice-barge-in', () => ({ monitorSpeechDuringPlayback: () => () => undefined }))
vi.mock('@/lib/voice-client-direct', async original => ({
  ...(await original<object>()),
  directTtsConfig: async () => ({
    api_key: 'fixture',
    base_url: 'https://tts.invalid/v1',
    min_len: 20,
    mode: 'direct',
    model: 'kokoro',
    provider: 'deepinfra',
    speed: null,
    voice: 'af_bella',
    wire: 'openai-speech'
  }),
  synthesizeSpeechClientDirect: async (_tts: unknown, text: string) => {
    requested.push(text)

    return text === HELD ? new Promise<ArrayBuffer>(() => undefined) : new ArrayBuffer(8)
  }
}))
vi.mock('@/lib/thinking-sound', () => ({ startThinkingSound: vi.fn(), stopThinkingSound: vi.fn() }))
vi.mock('@/lib/voice-ack-cache', () => ({ cachedVoiceAck: () => null, warmVoiceAcks: vi.fn(async () => undefined) }))
vi.mock('@/lib/stt-lease', () => ({ syncSttLease: vi.fn(async () => undefined), VOICE_INPUT_LEASE: 'voice' }))
vi.mock('@/hermes', async original => ({
  ...(await original<object>()),
  speakText: vi.fn(async () => ({ data_url: 'data:reply', mime_type: 'audio/mpeg', ok: true }))
}))

const mic = {
  cancel: vi.fn(),
  start: vi.fn(async () => undefined),
  stop: vi.fn(async () => ({ audio: new Blob(['q']), durationMs: 900, heardSpeech: true }))
}
vi.mock('./use-mic-recorder', async () => ({
  openSharedMic: (await import('@/test/fake-shared-mic')).openFakeSharedMic,
  useMicRecorder: () => ({ handle: mic, levelStore: { get: () => 0, listen: () => () => undefined } })
}))

class PageAudio extends EventTarget {
  ended = false
  muted = false
  paused = true
  load() {}
  pause() {}
  async play() {
    setTimeout(() => {
      this.ended = true
      this.dispatchEvent(new Event('ended'))
    }, 20)
  }
}

class PageContext {
  currentTime = 0
  destination = {}
  sampleRate = 48_000
  state = 'running'
  close = async () => undefined
  resume = async () => undefined
  decodeAudioData = async () => ({ duration: 0.05 })
  createAnalyser = () => ({ connect: vi.fn(), frequencyBinCount: 8, getByteFrequencyData: vi.fn() })
  createMediaElementSource = () => ({ connect: vi.fn() })
  createGain = () => ({ connect: vi.fn(), disconnect: vi.fn(), gain: fakeGainParam() })
  createBufferSource = () => ({ buffer: null, connect: vi.fn(), start: vi.fn(), stop: vi.fn() })
}

const wrapper = ({ children }: { children: React.ReactNode }) => (
  <I18nProvider configClient={null} initialLocale="en">
    {children}
  </I18nProvider>
)

const until = (check: () => void) => waitFor(check, { timeout: 4_000 })

async function callPreparingReply() {
  let reply: null | { id: string; pending: boolean; text: string } = null
  let setBusy: (busy: boolean) => void = () => undefined
  let asked = 0

  const hook = renderHook(
    ({ busy }) =>
      useVoiceConversation({
        busy,
        consumePendingResponse: () => (reply = null),
        enabled: true,
        onInterrupt: vi.fn(),
        onSubmit: async () => {
          asked += 1
          setBusy(true)
        },
        onTranscribeAudio: async () => 'What is the weather?',
        pendingResponse: () => reply
      }),
    { initialProps: { busy: false }, wrapper }
  )

  setBusy = busy => hook.rerender({ busy })
  render(<VoicePlaybackActivity />, { wrapper })

  const listens = () => until(() => expect(hook.result.current.status).toBe('listening'))

  const answer = async (text: string) => {
    const before = asked
    await listens()
    await act(async () => hook.result.current.stopTurn())
    await until(() => expect(asked).toBe(before + 1))
    reply = { id: `a${asked}`, pending: false, text }
    await act(async () => setBusy(false))
    await until(() => expect(requested).toContain(text))
  }

  await act(async () => hook.result.current.start())
  await answer(HELD)

  return { answer, listens }
}

beforeEach(() => {
  requested.length = 0
  vi.mocked(speakText).mockClear()
  vi.stubGlobal('Audio', PageAudio)
  vi.stubGlobal('AudioContext', PageContext)
})

afterEach(() => {
  cleanup()
  stopVoicePlayback()
  vi.unstubAllGlobals()
})

it('keeps a reply quiet when Stop is pressed before its first audio, and speaks the next one', async () => {
  const call = await callPreparingReply()

  await act(async () => void fireEvent.click(screen.getByRole('button', { name: 'Stop' })))
  await call.listens()

  await call.answer(NEXT)
  await call.listens()
  expect(speakText).not.toHaveBeenCalled()
})

it('still speaks a reply that other speech replaced before its first audio', async () => {
  await callPreparingReply()

  await act(async () => void playSpeechText(OTHER, { source: 'voice-conversation' }))
  await until(() => expect(speakText).toHaveBeenCalledWith(HELD, expect.anything()))
})
