// @vitest-environment jsdom
import { describe, expect, it, vi } from 'vitest'

import { $voiceLongReplyWords } from '@/store/voice-prefs'

import { admissionChat, useAdmissionChatSetup } from './use-voice-live-conversation.busy-mode.fixture'

// The spoken-reply word cap (`voice.long_reply_words`) is read once per delegation and held for its
// whole answer. The sentences already handed to the voice stay handed over, so a cap lowered
// mid-answer would cut the text back under them and the voice would be told the full answer is in
// the chat right after it read it (PR #180916 review).

vi.mock('@/lib/gemini-live', async () => (await import('./use-voice-live-conversation.busy-mode.fixture')).geminiLiveMock())

/** The pointer a cut answer closes with (`wrapUpLine`). */
const POINTER = 'the full answer is in the chat'
const sentence = (n: number) => `This sentence number ${n} has exactly ten words in it.`
const FOUR = [1, 2, 3, 4].map(sentence).join(' ')

describe('Live voice: the spoken-reply word cap is held for one answer', () => {
  useAdmissionChatSetup()

  it('does not point to the chat when the cap is lowered while the answer is being written', async () => {
    $voiceLongReplyWords.set(60)
    const { chat, idle, push, said, say, start, wait } = await admissionChat()

    await say('del-1', 'Run the slow build')
    start('adm-run', 'u-a', 'Run the slow build')
    await wait(2_000)

    // The answer streams in under the default cap: nothing is cut.
    push('a-1', 'assistant', FOUR)
    Object.assign(chat.messages.at(-1)!, { pending: true })
    await wait(2_000)

    // The setting lands while the same answer is still being written, then it finishes with a question.
    $voiceLongReplyWords.set(10)
    const answer = chat.messages.at(-1)!
    Object.assign(answer, { pending: false })
    ;(answer.parts[0] as { text: string }).text = `${FOUR} More details. What would you choose?`
    idle()
    await wait(5_000)

    const spoken = said('del-1')

    // Held at 60 the whole 46-word answer fits, so it is read to its question with no pointer. Read
    // per tick, the answer would be cut back to its first sentence and the voice would point to the
    // chat for an answer it had just finished reading.
    expect(spoken).toContain('What would you choose?')
    expect(spoken).not.toContain(POINTER)
  })
})