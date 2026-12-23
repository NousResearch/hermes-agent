// Turning read-aloud off must silence the reply it is reading right now, in this
// window and when another window flips the switch (Discord report: "the off
// toggle does nothing"). A reply started by hand from its message button is not
// the toggle's to stop.

import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { assistantTextPart, type ChatMessage } from '@/lib/chat-messages'
import { clearHeldTurnForTests } from '@/lib/speech-delivery/sink'
import { haltVoicePlayback, playSpeechText } from '@/lib/voice-playback'
import type * as VoicePlayback from '@/lib/voice-playback'
import { setVoicePlaybackState } from '@/store/voice-playback'
import { $autoSpeakReplies } from '@/store/voice-prefs'

import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '../scope'

import { useAutoSpeakReplies } from './use-auto-speak-replies'

vi.mock('@/lib/voice-playback', async importOriginal => ({
  ...(await importOriginal<typeof VoicePlayback>()),
  haltVoicePlayback: vi.fn(),
  playSpeechText: vi.fn(),
  prefetchSpeechSpan: vi.fn()
}))

const IDLE = { audioElement: null, messageId: null, sequence: 0, source: null, status: 'idle' as const }

let row = 0

function turn(id: string): ChatMessage[] {
  row += 1

  return [
    { id: `u-${id}`, parts: [assistantTextPart('question')], role: 'user', rowId: 7000 + row },
    { id, parts: [assistantTextPart('A long answer that is being read right now.')], role: 'assistant' }
  ]
}

function mountReading() {
  const $messages = atom<ChatMessage[]>([])

  // The clip plays until the test ends: the switch is flipped while it is being read.
  vi.mocked(playSpeechText).mockImplementation((_text, options) => {
    setVoicePlaybackState({ ...IDLE, messageId: options?.messageId ?? null, source: 'read-aloud', status: 'speaking' })

    return new Promise<boolean>(() => {})
  })

  renderHook(() => useAutoSpeakReplies({ conversationActive: false, sessionId: 'session-off' }), {
    wrapper: ({ children }) => (
      <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, $messages }}>{children}</ComposerScopeProvider>
    )
  })

  return $messages
}

describe('turning read-aloud off stops the reply being read', () => {
  afterEach(() => {
    cleanup()
    clearHeldTurnForTests()
    $autoSpeakReplies.set(false)
    setVoicePlaybackState({ ...IDLE })
    vi.clearAllMocks()
  })

  it.each([
    ['in this window', () => $autoSpeakReplies.set(false)],
    [
      'from another window',
      () => {
        localStorage.setItem('hermes.desktop.autoSpeakReplies', 'false')
        window.dispatchEvent(
          new StorageEvent('storage', { key: 'hermes.desktop.autoSpeakReplies', newValue: 'false', oldValue: 'true' })
        )
      }
    ]
  ])('%s', async (_where, turnOff) => {
    $autoSpeakReplies.set(true)
    const $messages = mountReading()

    act(() => $messages.set(turn('r1')))
    await waitFor(() => expect(playSpeechText).toHaveBeenCalledTimes(1))

    act(turnOff)

    expect($autoSpeakReplies.get()).toBe(false)
    expect(haltVoicePlayback).toHaveBeenCalledTimes(1)
  })

  it('leaves a reply the user started from its own button playing', async () => {
    $autoSpeakReplies.set(true)
    mountReading()

    // The message's own "read aloud" button, not the auto-speak hook.
    setVoicePlaybackState({ ...IDLE, messageId: 'older', source: 'read-aloud', status: 'speaking' })

    act(() => $autoSpeakReplies.set(false))

    expect(haltVoicePlayback).not.toHaveBeenCalled()
  })
})
