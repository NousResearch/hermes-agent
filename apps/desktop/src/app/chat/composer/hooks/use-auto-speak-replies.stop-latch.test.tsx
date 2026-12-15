import { act, cleanup, renderHook } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { assistantTextPart, type ChatMessage, chatMessageText } from '@/lib/chat-messages'
import { clearSpokenRepliesForTests, markAssistantIdSpoken, resolveSpokenReply } from '@/lib/spoken-reply'
import { playSpeechText } from '@/lib/voice-playback'
import { setVoicePlaybackState } from '@/store/voice-playback'
import { $autoSpeakReplies, pauseAutoSpeak, resumeAutoSpeak } from '@/store/voice-prefs'

import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '../scope'

import { clearOwnedSpeechTurnsForTests, useAutoSpeakReplies } from './use-auto-speak-replies'

vi.mock('@/lib/voice-playback', () => ({
  playSpeechText: vi.fn(async () => true),
  stopVoicePlayback: vi.fn(),
}))

const SESSION_ID = 'session-stop-latch'
const IDLE = { audioElement: null, messageId: null, sequence: 0, source: null, status: 'idle' as const }

function assistant(id: string, text: string): ChatMessage {
  return { id, parts: [assistantTextPart(text)], role: 'assistant' }
}

describe('auto-speak Stop latch', () => {
  afterEach(() => {
    cleanup()
    clearSpokenRepliesForTests()
    clearOwnedSpeechTurnsForTests()
    $autoSpeakReplies.set(false)
    resumeAutoSpeak()
    setVoicePlaybackState({ ...IDLE })
    vi.clearAllMocks()
  })

  it('holds replies after Stop until resume consumes the paused backlog', () => {
    $autoSpeakReplies.set(true)
    const $messages = atom<ChatMessage[]>([assistant('first', 'already here')])
    const pendingReply = () => {
      const messages = $messages.get()
      const last = messages.findLast(message => message.role === 'assistant')
      const spoken = resolveSpokenReply(SESSION_ID, messages)
      if (!last || last.id === spoken?.id) return null
      return { id: last.id, pending: false, text: chatMessageText(last) }
    }
    const markSpoken = () => {
      const messages = $messages.get()
      const last = messages.findLast(message => message.role === 'assistant')
      if (last) markAssistantIdSpoken(SESSION_ID, messages, last.id)
    }
    renderHook(() => useAutoSpeakReplies({
      conversationActive: false,
      failureLabel: 'failed',
      markSpoken,
      pendingReply,
      sessionId: SESSION_ID,
    }), {
      wrapper: ({ children }) => <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, $messages }}>{children}</ComposerScopeProvider>,
    })

    act(() => {
      pauseAutoSpeak()
      $messages.set([assistant('first', 'already here'), assistant('later', 'after stop')])
    })
    expect(playSpeechText).not.toHaveBeenCalled()

    act(() => resumeAutoSpeak())
    expect(resolveSpokenReply(SESSION_ID, $messages.get())?.id).toBe('later')
    expect(playSpeechText).not.toHaveBeenCalled()
  })
})
