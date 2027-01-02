// @vitest-environment jsdom
// #170924: a browser refuses sound until the page is tapped. The reply that should be read aloud
// waits for that tap, plays once, and is gone when its chat is. The browser's refusal is Chromium's:
// play() rejects and an AudioContext's resume() stays pending.
import { act, cleanup, createEvent, fireEvent, render, renderHook, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { speakText } from '@/hermes'
import { I18nProvider } from '@/i18n'
import { assistantTextPart, type ChatMessage } from '@/lib/chat-messages'
import { clearHeldTurnForTests } from '@/lib/speech-delivery/sink'
import { stopVoicePlayback } from '@/lib/voice-playback'
import { forgetUnlockedSoundForTests } from '@/lib/voice-sound-gate'
import { $autoSpeakReplies } from '@/store/voice-prefs'

import { PortalMicButton } from '../portal/portal-mic-button'
import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '../scope'
import { VoicePlaybackActivity } from '../voice-activity'

import { useAutoSpeakReplies } from './use-auto-speak-replies'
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
  const { dictate, voiceStatus } = useVoiceRecorder({
    focusInput: () => undefined,
    onTranscribeAudio: async () => '',
    onTranscript: () => undefined
  })

  return (
    <PortalMicButton
      disabled={false}
      onDictate={dictate}
      status={voiceStatus}
    />
  )
}

const wait = (ms: number) => act(() => vi.advanceTimersByTimeAsync(ms))
// The ledger outlives a test, as it does a chat: each test has prompts of its own.
let page = 0

/** A prompt and its reply. */
const reply = (id: string, text: string): ChatMessage[] => [
  { id: `user-${page}-${id}`, parts: [assistantTextPart(id)], role: 'user', submissionId: `${page}-${id}` },
  { id: `${page}-${id}`, parts: [assistantTextPart(text)], role: 'assistant' }
]

function openChat() {
  const $messages = atom<ChatMessage[]>([])

  const view = renderHook(
    ({ sessionId }) =>
      useAutoSpeakReplies({ conversationActive: false, sessionId }),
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
  page += 1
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
  clearHeldTurnForTests()
  $autoSpeakReplies.set(false)
  vi.useRealTimers()
  vi.unstubAllGlobals()
  vi.clearAllMocks()
})

it('drops the waiting reply with its chat, and never speaks it later', async () => {
  const { $messages, show } = openChat()
  act(() => $messages.set([...reply('a1', 'from chat A')]))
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
  act(() => $messages.set([...reply('a1', 'first')]))
  await wait(60_000)
  expect(played).toEqual([])
  expect(screen.getByText('Tap to hear the reply')).toBeTruthy()

  act(() => $messages.set([...reply('a1', 'first'), ...reply('a2', 'second')]))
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
  act(() => $messages.set([...reply('a1', 'private')]))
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
  act(() => $messages.set([...reply('a1', 'first')]))
  await wait(1_000)
  act(() => tapWithoutClick(window.document.body))
  await wait(1_000)
  expect(played).toEqual(['first'])

  act(() => stopVoicePlayback())
  forgetUnlockedSoundForTests()
  allowed = false
  act(() => $messages.set([...reply('a1', 'first'), ...reply('a2', 'second')]))
  await wait(1_000)
  allowed = true
  act(() => void fireEvent.keyDown(window.document.body, { key: 'Enter' }))
  await wait(1_000)
  expect(played).toEqual(['first', 'second'])
})

it('the dictation mic cancels the waiting reply, and nothing is read until the mic is free', async () => {
  const { $messages } = openChat()
  act(() => $messages.set([...reply('a1', 'old')]))
  await wait(1_000)

  allowed = true
  act(() => void fireEvent.click(screen.getByRole('button', { name: 'Dictate' })))
  expect(screen.queryByText('Tap to hear the reply')).toBeNull()

  // The browser is still asking for the microphone when the next reply lands.
  act(() => $messages.set([...reply('a1', 'old'), ...reply('a2', 'new')]))
  await wait(1_000)
  expect(played).toEqual([])

  await act(async () => mic.answer(new Error('refused')))
  await wait(1_000)
  expect(played).toEqual(['new'])
})

it('a chat switch while the browser is still being asked leaves nothing waiting', async () => {
  const { $messages, show } = openChat()
  act(() => $messages.set([...reply('a1', 'from chat A')]))
  await wait(100)
  act(() => show('chat-b'))
  await wait(1_000)
  expect(screen.queryByText('Tap to hear the reply')).toBeNull()
})

it('synthesizes nothing before the tap, and then reads a long reply through once', async () => {
  const { $messages } = openChat()

  const parts = [
    'The ferry leaves the northern pier at seven. It crosses the wide bay in about forty minutes, calling at both of the outer islands on the way.',
    'Bring a warm coat and two sandwiches. The upper deck is windy even in July, and the small kiosk on board closes early.',
    'Your ticket also covers the last crossing home. Ask the purser for a stamp before you step ashore on the far side.'
  ]

  act(() => $messages.set([...reply('a1', parts.join('\n\n'))]))
  await wait(30_000)
  expect(screen.queryByRole('button', { name: 'Pause' })).toBeNull()
  expect(speakText).not.toHaveBeenCalled()

  act(() => tap())
  await wait(1_000)
  expect(played.join(' ')).toContain('ferry')
  expect(screen.getByRole('button', { name: 'Pause' })).toBeTruthy()
})

it('starting dictation stops the reply being read, and it is not read again afterwards', async () => {
  allowed = true
  const { $messages } = openChat()
  act(() => $messages.set([...reply('a1', 'Granite steps lead down to the harbour.')]))
  await wait(1_000)
  expect(played).toHaveLength(1)

  act(() => void fireEvent.click(screen.getByRole('button', { name: 'Dictate' })))
  expect(screen.queryByText('Reading aloud')).toBeNull()

  await act(async () => mic.answer(new Error('refused')))
  await wait(5_000)
  expect(played).toHaveLength(1)
})
