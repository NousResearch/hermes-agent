import { describe, expect, it } from 'vitest'

import { opensHiddenTurn } from './hidden-turn'
import type { ChatMessage } from './types'

const user = { id: 'u', parts: [], role: 'user' } as ChatMessage
const answer = { id: 'a', parts: [], role: 'assistant' } as ChatMessage

describe('a live turn with no row before it', () => {
  it('starts its own turn when it begins right after the previous reply', () => {
    // A background job's wake: the turn began with the answer as the newest row.
    expect(opensHiddenTurn([user, answer], 'a')).toBe(true)
    // A turn the user's own message started belongs to that message.
    expect(opensHiddenTurn([user], 'u')).toBe(false)
    // A stopped reply the turn goes on with is the same turn.
    expect(opensHiddenTurn([user, { ...answer, continued: true }], 'a')).toBe(false)
    // Something drawn since the turn started (its own first bubble) owns the boundary already.
    expect(opensHiddenTurn([user, answer, { ...answer, id: 'b' }], 'a')).toBe(false)
  })
})
