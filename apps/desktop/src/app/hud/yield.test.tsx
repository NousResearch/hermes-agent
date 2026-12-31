// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeAll, beforeEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { trackUnsentInput } from '@/store/unsent-input'
import { $voicePlayback, setVoicePlaybackState } from '@/store/voice-playback'

import { useComposerVoice } from '../chat/composer/hooks/use-composer-voice'

import { useHudYield } from './yield'

const mic = vi.hoisted(() => {
  const state = {
    cancel: vi.fn(),
    recording: false,
    start: vi.fn(async () => void (state.recording = true)),
    stop: vi.fn(async () => {
      state.recording = false

      return { audio: new Blob(['clip']) }
    })
  }

  return state
})

vi.mock('../chat/composer/hooks/use-mic-recorder', () => ({
  useMicRecorder: () => ({ handle: mic, recording: mic.recording })
}))
vi.mock('../chat/composer/hooks/use-voice-conversation', () => ({
  useVoiceConversation: () => ({ end: vi.fn(), status: 'idle' })
}))
vi.mock('../chat/composer/hooks/use-voice-live-conversation', () => ({
  useVoiceLiveConversation: () => ({ end: vi.fn(), status: 'idle' })
}))
vi.mock('@/lib/stt-lease', () => ({ VOICE_INPUT_LEASE: 'voice', syncSttLease: vi.fn(async () => undefined) }))
vi.mock('@/lib/tts-lease', async load => ({ ...(await load<object>()), syncTtsLease: vi.fn(async () => undefined) }))
vi.mock('@/store/wake-word', async load => ({
  ...(await load<object>()),
  pauseWakeWord: vi.fn(async () => undefined),
  resumeWakeAfterVoice: vi.fn(async () => undefined)
}))

let ask: (() => boolean) | undefined

beforeAll(() => {
  window.hermesDesktop = {
    hud: { onYieldRequest: (answer: () => boolean) => ((ask = answer), () => undefined) }
  } as never
})

beforeEach(() => void renderHook(() => useHudYield()))

afterEach(() => {
  cleanup()
  mic.recording = false
})

/** What the HUD answers when a Dock click asks it to close. */
const clickDock = () => (ask?.() ? 'HUD closes' : 'HUD stays')

function hudComposer() {
  const transcript = Promise.withResolvers<string>()
  const insertText = vi.fn()

  const { result } = renderHook(
    () =>
      useComposerVoice({
        busy: false,
        clearDraft: vi.fn(),
        disabled: false,
        focusInput: vi.fn(),
        insertText,
        onSubmit: vi.fn(async () => true),
        onTranscribeAudio: () => transcript.promise,
        sessionId: 'chat',
        sessionKey: 'chat',
        target: 'main'
      }),
    {
      wrapper: ({ children }: { children: ReactNode }) => (
        <I18nProvider configClient={null} initialLocale="en">
          {children}
        </I18nProvider>
      )
    }
  )

  return { insertText, transcript, voice: () => result.current }
}

it('keeps a HUD that is recording, until its words are in the draft', async () => {
  const hud = hudComposer()
  expect(clickDock()).toBe('HUD closes')

  await act(async () => hud.voice().dictate())
  expect(hud.voice().voiceStatus).toBe('recording')
  expect(clickDock()).toBe('HUD stays')

  // Another window starts voice: it owns the microphone now, this take is still being transcribed.
  const otherWindow = new BroadcastChannel('hermes:voice-owner')
  otherWindow.postMessage({ claim: { conversation: false, token: 'other-window:1' } })
  await vi.waitFor(() => expect(hud.voice().voiceStatus).toBe('transcribing'))
  otherWindow.close()
  expect(clickDock()).toBe('HUD stays')

  await act(async () => hud.transcript.resolve('the words'))
  expect(hud.insertText).toHaveBeenCalledWith('the words')
  expect(clickDock()).toBe('HUD closes')
})

it('keeps a HUD that waits for its transcript', async () => {
  const hud = hudComposer()

  await act(async () => hud.voice().dictate())
  await act(async () => hud.voice().stopDictation())
  expect(hud.voice().voiceStatus).toBe('transcribing')
  expect(clickDock()).toBe('HUD stays')

  await act(async () => hud.transcript.resolve('the words'))
  expect(clickDock()).toBe('HUD closes')
})

it('keeps a HUD in a call, or reading a reply aloud', async () => {
  const hud = hudComposer()

  await act(async () => hud.voice().startConversation())
  expect(clickDock()).toBe('HUD stays')
  await act(async () => hud.voice().endConversation())
  expect(clickDock()).toBe('HUD closes')

  const quiet = $voicePlayback.get()
  setVoicePlaybackState({ ...quiet, source: 'read-aloud', status: 'speaking' })
  expect(clickDock()).toBe('HUD stays')
  setVoicePlaybackState(quiet)
  expect(clickDock()).toBe('HUD closes')
})

it('keeps a HUD with an attached file; typed text alone moves over', () => {
  expect(clickDock()).toBe('HUD closes')

  let attached = true
  const release = trackUnsentInput(() => attached)
  expect(clickDock()).toBe('HUD stays')

  attached = false
  expect(clickDock()).toBe('HUD closes')
  release()
})
