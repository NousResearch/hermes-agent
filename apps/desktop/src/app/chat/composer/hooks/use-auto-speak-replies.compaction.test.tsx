import { act, cleanup, renderHook } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, expect, it, vi } from 'vitest'

import { assistantTextPart, type ChatMessage, toChatMessages } from '@/lib/chat-messages'
import { clearSpokenRepliesForTests, spokenReplyOf } from '@/lib/spoken-reply'
import { playSpeechText } from '@/lib/voice-playback'
import { setVoicePlaybackState } from '@/store/voice-playback'
import { $autoSpeakReplies } from '@/store/voice-prefs'

import { createAmbientClaimArbiter } from '../../../../../electron/event-dedupe'
import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '../scope'

import { voiceReplyReaders } from './live-voice-admissions'
import { clearOwnedSpeechTurnsForTests, useAutoSpeakReplies } from './use-auto-speak-replies'

vi.mock('@/lib/voice-playback', () => ({ playSpeechText: vi.fn() }))

const idle = { audioElement: null, messageId: null, sequence: 0, source: null, status: 'idle' as const }

afterEach(() => {
  cleanup()
  clearSpokenRepliesForTests()
  clearOwnedSpeechTurnsForTests()
  $autoSpeakReplies.set(false)
  setVoicePlaybackState({ ...idle })
  Reflect.deleteProperty(window, 'hermesDesktop')
  vi.clearAllMocks()
})

const storedTurn = (id: number, turn: string) =>
  toChatMessages([
    { id, role: 'user', content: 'Check it', display_metadata: JSON.stringify({ submission_id: turn }) },
    { id: id + 1, role: 'assistant', content: 'Done.', message_uid: `reply-${turn}` }
  ])

// #175373: an in-place compaction reinserts the retained tail under fresh row ids.
// Exercise the reader and the cross-window claims, with only audio playback stubbed.
it.each(['after an idle hour', 'during playback'])('does not repeat the last reply when compacted %s', async timing => {
  let now = 0
  const owns = createAmbientClaimArbiter()
  const claimAmbientCue = vi.fn(async (key: string) => owns(key, now))
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { claimAmbientCue } })
  vi.mocked(playSpeechText).mockImplementation(async () => {
    setVoicePlaybackState({ ...idle, source: 'read-aloud', status: 'speaking' })

    return true
  })

  const $messages = atom<ChatMessage[]>(storedTurn(1, 'first'))
  const { pendingResponse, consumePendingResponse } = voiceReplyReaders(
    () => $messages.get(),
    's',
    () => false
  )
  $autoSpeakReplies.set(true)
  renderHook(
    () =>
      useAutoSpeakReplies({
        conversationActive: false,
        failureLabel: 'failed',
        markSpoken: consumePendingResponse,
        pendingReply: pendingResponse,
        sessionId: 's'
      }),
    {
      wrapper: ({ children }) => (
        <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, $messages }}>{children}</ComposerScopeProvider>
      )
    }
  )

  const tail = storedTurn(7, 'kept')
  if (timing === 'during playback') {
    // A streamed reply can be spoken before the first history refresh assigns its uid. Its
    // completion names its stored row, written after the compaction that moved its turn.
    const part = { ...assistantTextPart('Done.'), sourceRowId: 11 }
    tail[1] = { id: 'assistant-stream-1', role: 'assistant', parts: [part] }
  }

  await act(async () => {
    $messages.set([...storedTurn(1, 'first'), ...tail])
  })
  expect(playSpeechText).toHaveBeenCalledTimes(1)

  if (timing === 'after an idle hour') {
    setVoicePlaybackState({ ...idle })
    now += 60 * 60_000
  }

  claimAmbientCue.mockClear()
  const compacted = storedTurn(10, 'kept')
  await act(async () => {
    $messages.set(compacted)
    setVoicePlaybackState({ ...idle })
  })
  expect(playSpeechText).toHaveBeenCalledTimes(1)
  expect(claimAmbientCue).not.toHaveBeenCalled()
  expect(spokenReplyOf('s')).toMatchObject({ id: compacted[1].id, messageUid: 'reply-kept', turnIndex: 0 })

  // A later answer can have exactly the same words, once the first one's speech claim ran out.
  now += 60 * 60_000
  const next = storedTurn(12, 'another')
  await act(async () => {
    $messages.set([...compacted, ...next])
  })
  expect(playSpeechText).toHaveBeenCalledTimes(2)
  expect(playSpeechText).toHaveBeenLastCalledWith('Done.', expect.objectContaining({ messageId: next[1].id }))
})
