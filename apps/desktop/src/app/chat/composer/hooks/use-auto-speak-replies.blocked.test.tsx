// @vitest-environment jsdom
// #170924: a browser refuses sound until the page is tapped. The reply that should be read aloud
// waits for that tap, plays once, and is gone when its chat is. The browser's refusal is Chromium's:
// play() rejects and an AudioContext's resume() stays pending.
import { act, cleanup, render, renderHook, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { speakText } from '@/hermes'
import { I18nProvider } from '@/i18n'
import { assistantTextPart, type ChatMessage, chatMessageText } from '@/lib/chat-messages'
import { clearSpokenRepliesForTests, markAssistantIdSpoken, resolveSpokenReply } from '@/lib/spoken-reply'
import { stopVoicePlayback } from '@/lib/voice-playback'
import { forgetUnlockedSoundForTests } from '@/lib/voice-sound-gate'
import { $autoSpeakReplies } from '@/store/voice-prefs'

import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '../scope'
import { VoicePlaybackActivity } from '../voice-activity'

import { clearOwnedSpeechTurnsForTests, useAutoSpeakReplies } from './use-auto-speak-replies'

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
  window.dispatchEvent(new Event('pointerup'))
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
