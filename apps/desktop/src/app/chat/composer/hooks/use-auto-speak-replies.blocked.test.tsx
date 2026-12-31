// @vitest-environment jsdom
// #170924: a browser refuses sound until the page is tapped. The reply that should be read aloud
// waits for that tap, plays once, and is gone when its chat is. The browser's refusal is Chromium's:
// play() rejects and an AudioContext's resume() stays pending.
import { act, cleanup, createEvent, fireEvent, render, renderHook, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { speakText } from '@/hermes'
import { I18nProvider } from '@/i18n'
import { assistantTextPart, type ChatMessage, chatMessageText } from '@/lib/chat-messages'
import { clearSpokenRepliesForTests, markAssistantIdSpoken, resolveSpokenReply } from '@/lib/spoken-reply'
import { stopVoicePlayback } from '@/lib/voice-playback'
import { forgetUnlockedSoundForTests } from '@/lib/voice-sound-gate'
import { $autoSpeakReplies } from '@/store/voice-prefs'

import { PortalMicButton } from '../portal/portal-mic-button'
import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '../scope'
import { VoicePlaybackActivity } from '../voice-activity'

import { clearOwnedSpeechTurnsForTests, useAutoSpeakReplies } from './use-auto-speak-replies'
import { useVoiceRecorder } from './use-voice-recorder'

vi.mock('@/lib/platform', async original => ({
  ...(await original<object>()),
  isBrowserHostedDesktop: () => true
}))
vi.mock('@/lib/voice-client-direct', async original => ({
  ...(await original<object>()),
  directTtsConfig: vi.fn(async () => null)
}))
vi.mock('@/hermes', async original => ({
  ...(await original<object>()),
  speakText: vi.fn(async (text: string) => ({ data_url: `data:reply,${text}`, mime_type: 'audio/mpeg', ok: true }))
}))

// The microphone itself: its permission question stays open until the test answers it.
const mic = vi.hoisted(() => ({ answer: (_error?: Error) => {} }))
vi.mock('./use-mic-recorder', async () => {
  const levelStore = (await import('nanostores')).atom(0)

  const handle = {
    cancel: () => undefined,
    start: () =>
      new Promise<void>((resolve, reject) => {
        mic.answer = error => (error ? reject(error) : resolve())
      }),
    stop: async () => null
  }

  return { useMicRecorder: () => ({ handle, levelStore, recording: false }) }
})

let allowed = false
let played: string[] = []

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

    if (this.src.startsWith('data:reply,')) {
      played.push(this.src.slice('data:reply,'.length))
    }
  }
}

class PageAudioContext extends EventTarget {
  destination = {}
  state = 'suspended'
  createAnalyser = () => ({ connect: () => undefined })
  createMediaElementSource = () => ({ connect: () => undefined })
  resume() {
    if (!allowed) {
      return new Promise<void>(() => undefined)
    }

    this.state = 'running'

    return Promise.resolve()
  }
}

function tap() {
  allowed = true
  fireEvent.click(window.document.body)
}

/** A finger's tap as iPhone Safari may report it: pointer and touch events, but no click. */
function tapWithoutClick(target: HTMLElement) {
  allowed = true
  const point = { clientX: 5, clientY: 5, identifier: 0 }
  const press = { bubbles: true, clientX: 5, clientY: 5, isPrimary: true, pointerType: 'touch' }
  target.dispatchEvent(new PointerEvent('pointerdown', press))
  fireEvent(target, createEvent.touchStart(target, { changedTouches: [point], touches: [point] }))
  target.dispatchEvent(new PointerEvent('pointerup', press))
  fireEvent(target, createEvent.touchEnd(target, { changedTouches: [point], touches: [] }))
}

function Dictation() {
  const { dictate, voiceActivityState, voiceStatus } = useVoiceRecorder({
    focusInput: () => undefined,
    onTranscribeAudio: async () => '',
    onTranscript: () => undefined
  })

  return (
    <PortalMicButton
      disabled={false}
      levelStore={voiceActivityState.levelStore}
      onDictate={dictate}
      status={voiceStatus}
    />
  )
}

const wait = (ms: number) => act(() => vi.advanceTimersByTimeAsync(ms))
const reply = (id: string, text: string): ChatMessage => ({ id, parts: [assistantTextPart(text)], role: 'assistant' })

function openChat() {
  const $messages = atom<ChatMessage[]>([])

  const lastReply = () => $messages.get().findLast(message => message.role === 'assistant')

  const view = renderHook(
    ({ sessionId }) =>
      useAutoSpeakReplies({
        conversationActive: false,
        failureLabel: 'failed',
        markSpoken: () => {
          const last = lastReply()

          if (last) {
            markAssistantIdSpoken(sessionId, $messages.get(), last.id)
          }
        },
        pendingReply: () => {
          const last = lastReply()

          return !last || last.id === resolveSpokenReply(sessionId, $messages.get())?.id
            ? null
            : { id: last.id, pending: false, text: chatMessageText(last) }
        },
        sessionId
      }),
    {
      initialProps: { sessionId: 'chat-a' },
      wrapper: ({ children }) => (
        <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, $messages }}>{children}</ComposerScopeProvider>
      )
    }
  )

  render(
    <I18nProvider configClient={null} initialLocale="en">
      <VoicePlaybackActivity />
      <Dictation />
    </I18nProvider>
  )

  return { $messages, show: (sessionId: string) => view.rerender({ sessionId }) }
}

beforeEach(() => {
  // Each test is a freshly loaded page, with no tap yet.
  forgetUnlockedSoundForTests()
  vi.useFakeTimers()
  vi.stubGlobal('Audio', PageAudio)
  vi.stubGlobal('AudioContext', PageAudioContext)
  allowed = false
  played = []
  $autoSpeakReplies.set(true)
})

afterEach(() => {
  cleanup()
  stopVoicePlayback()
  clearSpokenRepliesForTests()
  clearOwnedSpeechTurnsForTests()
  $autoSpeakReplies.set(false)
  vi.useRealTimers()
  vi.unstubAllGlobals()
  vi.clearAllMocks()
})

it('drops the waiting reply with its chat, and never speaks it later', async () => {
  const { $messages, show } = openChat()
  act(() => $messages.set([reply('a1', 'from chat A')]))
  await wait(1_000)
  expect(screen.getByText('Tap to hear the reply')).toBeTruthy()

  act(() => show('chat-b'))
  expect(screen.queryByText('Tap to hear the reply')).toBeNull()

  act(() => tap())
  await wait(1_000)
  expect(played).toEqual([])
  expect(speakText).not.toHaveBeenCalled()
})

it('says a tap is needed, holds past every timeout, then plays the newest reply once', async () => {
  const { $messages } = openChat()
  act(() => $messages.set([reply('a1', 'first')]))
  await wait(60_000)
  expect(played).toEqual([])
  expect(screen.getByText('Tap to hear the reply')).toBeTruthy()

  act(() => $messages.set([reply('a1', 'first'), reply('a2', 'second')]))
  await wait(1_000)
  act(() => tap())
  await wait(1_000)
  act(() => tap())
  await wait(1_000)
  expect(played).toEqual(['second'])
  expect(screen.getByText('Reading aloud')).toBeTruthy()
})

it('keys that only move around never play the waiting reply, and Stop cancels it on the touch alone', async () => {
  const { $messages } = openChat()
  act(() => $messages.set([reply('a1', 'private')]))
  await wait(1_000)
  allowed = true

  for (const key of ['Tab', 'ArrowDown', 'Escape', 'Shift']) {
    act(() => void fireEvent.keyDown(window.document.body, { key }))
    await wait(1_000)
  }

  expect(screen.getByText('Tap to hear the reply')).toBeTruthy()

  act(() => tapWithoutClick(screen.getByRole('button', { name: 'Stop' })))
  await wait(1_000)
  expect(screen.queryByText('Tap to hear the reply')).toBeNull()
  expect(played).toEqual([])
})

it('Enter with nothing focused, or a tap without its click, plays the waiting reply', async () => {
  const { $messages } = openChat()
  act(() => $messages.set([reply('a1', 'first')]))
  await wait(1_000)
  act(() => tapWithoutClick(window.document.body))
  await wait(1_000)
  expect(played).toEqual(['first'])

  act(() => stopVoicePlayback())
  forgetUnlockedSoundForTests()
  allowed = false
  act(() => $messages.set([reply('a1', 'first'), reply('a2', 'second')]))
  await wait(1_000)
  allowed = true
  act(() => void fireEvent.keyDown(window.document.body, { key: 'Enter' }))
  await wait(1_000)
  expect(played).toEqual(['first', 'second'])
})

it('the dictation mic cancels the waiting reply, and nothing is read until the mic is free', async () => {
  const { $messages } = openChat()
  act(() => $messages.set([reply('a1', 'old')]))
  await wait(1_000)

  allowed = true
  act(() => void fireEvent.click(screen.getByRole('button', { name: 'Dictate' })))
  expect(screen.queryByText('Tap to hear the reply')).toBeNull()

  // The browser is still asking for the microphone when the next reply lands.
  act(() => $messages.set([reply('a1', 'old'), reply('a2', 'new')]))
  await wait(1_000)
  expect(played).toEqual([])

  await act(async () => mic.answer(new Error('refused')))
  await wait(1_000)
  expect(played).toEqual(['new'])
})

it('a chat switch while the browser is still being asked leaves nothing waiting', async () => {
  const { $messages, show } = openChat()
  act(() => $messages.set([reply('a1', 'from chat A')]))
  await wait(100)
  act(() => show('chat-b'))
  await wait(1_000)
  expect(screen.queryByText('Tap to hear the reply')).toBeNull()
})
