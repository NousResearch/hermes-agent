// @vitest-environment jsdom
// A call's reply the browser has not allowed yet: the call does not claim Hermes is talking, and
// words spoken meanwhile are no interruption, unless part of the reply was already heard (#180493).
import { act, cleanup, render, renderHook, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { stopVoicePlayback, takeVoicePlaybackInterrupted } from '@/lib/voice-playback'
import { forgetUnlockedSoundForTests } from '@/lib/voice-sound-gate'
import { $voicePlayback } from '@/store/voice-playback'

import { PortalVoiceStrip } from '../portal/portal-voice-strip'

import { useVoiceConversation } from './use-voice-conversation'

interface BargeHandlers {
  onSpeech: (duringPlayback: boolean) => void
  onUtterance: (audio: Blob | null) => void
}

const barge = vi.hoisted(() => ({ last: null as BargeHandlers | null }))
vi.mock('@/lib/voice-barge-in', () => ({
  monitorSpeechDuringPlayback: (handlers: BargeHandlers) => {
    barge.last = handlers

    return () => undefined
  }
}))
vi.mock('@/lib/voice-client-direct', async original => ({
  ...(await original<object>()),
  directTtsConfig: vi.fn(async () => null)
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

let allowed = false
let playing: null | PageAudio = null
let context: null | PageContext = null

class PageAudio extends EventTarget {
  ended = false
  muted = false
  paused = true
  constructor(public src = '') {
    super()
  }
  load() {}
  pause() {}
  async play() {
    if (!allowed) {
      throw new DOMException('play() failed', 'NotAllowedError')
    }

    if (this.src === 'data:reply') {
      playing = this
    }
  }
}

class PageContext extends EventTarget {
  state = allowed ? 'running' : 'suspended'
  constructor() {
    super()
    context = this
  }
  resume() {
    return allowed ? Promise.resolve() : new Promise<void>(() => undefined)
  }
}

const wrapper = ({ children }: { children: React.ReactNode }) => (
  <I18nProvider configClient={null} initialLocale="en">
    {children}
  </I18nProvider>
)

/** A call whose first question was answered with `text`; the reply is about to be spoken. */
async function answeredCall(text: string) {
  const interrupted: boolean[] = []
  const words = ['What is the weather?', 'And tomorrow?']
  let reply: null | { id: string; pending: boolean; text: string } = null
  let setBusy: (busy: boolean) => void = () => undefined

  const hook = renderHook(
    ({ busy }) =>
      useVoiceConversation({
        busy,
        consumePendingResponse: () => (reply = null),
        enabled: true,
        onInterrupt: vi.fn(),
        // As the prompt submit does: the flag rides the next message.
        onSubmit: async () => {
          interrupted.push(takeVoicePlaybackInterrupted())
          setBusy(true)
        },
        onTranscribeAudio: async () => words.shift() ?? '',
        pendingResponse: () => reply
      }),
    { initialProps: { busy: false }, wrapper }
  )

  setBusy = busy => hook.rerender({ busy })

  await act(async () => hook.result.current.start())
  await vi.waitFor(() => expect(hook.result.current.status).toBe('listening'))
  await act(async () => hook.result.current.stopTurn())
  await vi.waitFor(() => expect(interrupted).toEqual([false]))
  reply = { id: 'a1', pending: false, text }
  await act(async () => setBusy(false))

  return { hook, interrupted }
}

const becomes = (status: string) =>
  vi.waitFor(() => act(async () => expect($voicePlayback.get().status).toBe(status)), { timeout: 4_000 })

async function talkOver() {
  await act(async () => barge.last?.onSpeech(false))
  await act(async () => barge.last?.onUtterance(new Blob(['a'])))
}

beforeEach(() => {
  window.document.documentElement.dataset.hermesDesktopHost = 'browser'
  vi.stubGlobal('Audio', PageAudio)
  vi.stubGlobal('AudioContext', PageContext)
  forgetUnlockedSoundForTests()
  allowed = false
  playing = null
})

afterEach(() => {
  cleanup()
  stopVoicePlayback()
  takeVoicePlaybackInterrupted()
  delete window.document.documentElement.dataset.hermesDesktopHost
  vi.unstubAllGlobals()
})

it('asks for the tap instead of claiming to talk, and words spoken meanwhile interrupt nothing', async () => {
  const { hook, interrupted } = await answeredCall('It is sunny.')
  await becomes('blocked')

  render(
    <PortalVoiceStrip
      conversation={{
        active: true,
        levelStore: atom(0),
        micLevelStore: atom(0),
        muted: false,
        onEnd: vi.fn(),
        onStart: vi.fn(),
        onStopTurn: vi.fn(),
        onToggleMute: vi.fn(),
        status: hook.result.current.status,
        wordsStore: atom('')
      }}
      disabled={false}
    />,
    { wrapper }
  )
  expect.soft(screen.queryByText(/talking/i)).toBeNull()
  expect.soft(screen.queryByText('Tap to hear the reply')).toBeTruthy()

  await talkOver()
  await vi.waitFor(() => expect(interrupted).toEqual([false, false]))
  expect($voicePlayback.get().status).toBe('idle')
})

it('counts a reply whose first sentence was heard before the browser blocked the rest', async () => {
  allowed = true
  const { interrupted } = await answeredCall('Saturday will be sunny and mild. Sunday will be cold with some rain.')
  await becomes('speaking')

  // The phone takes the sound away between two sentences.
  allowed = false
  context!.state = 'suspended'
  await act(async () => void playing!.dispatchEvent(new Event('ended')))
  await becomes('blocked')

  await talkOver()
  await vi.waitFor(() => expect(interrupted).toEqual([false, true]))
})
