import { describe, expect, it } from 'vitest'

import type { ChatMessage } from '@/lib/chat-messages'

import { chatMessagesEquivalent } from './message-equivalence'

// The backend flags a voice aside's follow-up row (display_metadata.voice_aside)
// while it builds that turn, so a refresh can read the row before the flag and
// a later refresh can add only the flag. Voice speech keys on it.
describe('a voice aside flag in the transcript comparison', () => {
  const row = {
    id: 'user-aside',
    parts: [{ text: 'How far along are you?\nAnd does it fold?', type: 'text' }],
    role: 'user'
  } as ChatMessage

  it('is a change when a refresh adds only the flag', () => {
    expect(chatMessagesEquivalent(row, { ...row, voiceAside: true })).toBe(false)
    expect(chatMessagesEquivalent({ ...row, voiceAside: true }, { ...row, voiceAside: true })).toBe(true)
  })
})
