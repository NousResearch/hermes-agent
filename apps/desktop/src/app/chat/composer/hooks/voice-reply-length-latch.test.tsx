// @vitest-environment jsdom
import { cleanup, renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import type { SpeechStreamSession } from '@/lib/voice-playback'
import { $voiceLongReplyWords } from '@/store/voice-prefs'

import { feedVoiceConversationSpeech, type PendingVoiceResponse, useSpokenReply } from './voice-conversation-speech'

// The spoken-reply word cap (`voice.long_reply_words`) is read once per reply and held for all of
// it. The speech paths only append, so a cap lowered while a reply is still being written would cut
// the text back under what was already fed and the reply's closing question would never reach the
// voice (PR #180916 review).

const POINTER = 'The full answer is in the chat.'
const sentence = (n: number) => `This sentence number ${n} has exactly ten words in it.`
const FOUR = [1, 2, 3, 4].map(sentence).join(' ')

/** One spoken reply through the real cap + append-only feed, as `useVoiceConversation` wires it.
 *  `speak` feeds a reply's current state; a new id starts a new speech session, as the hook does. */
function speaker() {
  let reply: PendingVoiceResponse = { id: 'r1', pending: false, text: FOUR }
  const { result } = renderHook(() =>
    useSpokenReply({ busy: false, pendingReply: () => reply, voiceCopy: { fullAnswerInChat: POINTER } })
  )

  const appended: string[] = []
  const session: SpeechStreamSession = {
    append: text => void appended.push(text),
    done: Promise.resolve('done'),
    finish: () => {}
  }
  const speechSession = { current: session }
  const activeResponseId = { current: reply.id }
  const spokenSource = { current: '' }
  const busy = { current: false }

  return {
    /** Feed `next` (or the current reply when omitted); returns what this feed appended. */
    speak: (next?: PendingVoiceResponse) => {
      if (next) {
        reply = next

        if (activeResponseId.current !== next.id) {
          activeResponseId.current = next.id
          spokenSource.current = ''
        }
      }

      const from = appended.length
      feedVoiceConversationSpeech(speechSession, activeResponseId, reply.id, result.current.pendingResponse, spokenSource, busy)

      return appended.slice(from).join(' ')
    }
  }
}

describe('spoken-reply word cap is held for one reply', () => {
  afterEach(() => {
    cleanup()
    $voiceLongReplyWords.set(60)
  })

  it('still speaks the closing question when the cap is lowered mid-reply', () => {
    $voiceLongReplyWords.set(60)
    const voice = speaker()

    // Four ten-word sentences stream in under the default cap: nothing is cut, all of it is fed.
    expect(voice.speak({ id: 'r1', pending: true, text: FOUR })).toBe(FOUR)

    // The setting lands while the same reply is still being written, then the reply finishes with a
    // question. Read per update, the cut would move back to the first sentence and the shorter text
    // would append nothing — the question would be lost.
    $voiceLongReplyWords.set(10)

    expect(voice.speak({ id: 'r1', pending: false, text: `${FOUR} More details. What would you choose?` })).toContain(
      'What would you choose?'
    )
  })

  const later: Array<[number, boolean]> = [
    [10, true],
    [0, false]
  ]

  it.each(later)('a later reply reads the cap afresh (%s words)', (words, cuts) => {
    $voiceLongReplyWords.set(60)
    const voice = speaker()
    expect(voice.speak()).toBe(FOUR)

    $voiceLongReplyWords.set(words)
    const spoken = voice.speak({ id: 'r2', pending: false, text: FOUR })

    if (cuts) {
      expect(spoken).toContain(POINTER)
      expect(spoken).not.toContain(sentence(4))
    } else {
      expect(spoken).toBe(FOUR)
    }
  })
})