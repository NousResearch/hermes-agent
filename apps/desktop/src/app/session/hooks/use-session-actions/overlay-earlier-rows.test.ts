import { describe, expect, it } from 'vitest'

import type { ChatMessage } from '@/lib/chat-messages'

import { overlayConcurrentMessageChanges } from './utils'

const row = (rowId: number, role: ChatMessage['role'], text: string): ChatMessage => ({
  id: `m${rowId}`,
  parts: [{ text, type: 'text' }],
  role,
  rowId
})

// A refreshed page holds only the newest rows of the chat on screen (#178062).
describe('overlayConcurrentMessageChanges with a page that starts below the first row on screen', () => {
  const older = [row(1, 'user', 'first question'), row(2, 'assistant', 'first answer')]
  const page = [row(3, 'user', 'second question'), row(4, 'assistant', 'second answer'), row(5, 'user', 'newest')]
  const baseline = [...older, ...page]
  const ids = (messages: ChatMessage[]) => messages.map(message => message.id)

  it('keeps the earlier rows above the page', () => {
    expect(ids(overlayConcurrentMessageChanges(page, baseline, baseline))).toEqual(['m1', 'm2', 'm3', 'm4', 'm5'])
  })

  it('keeps an earlier row that changed meanwhile in its place, and a new row at the end', () => {
    const reacted: ChatMessage = { ...older[1], reactions: [{ at: 1, author: 'user', emoji: '👍' }] }
    const arrived = row(6, 'assistant', 'newest answer')
    const shown = overlayConcurrentMessageChanges(page, baseline, [older[0], reacted, ...page, arrived])

    expect(ids(shown)).toEqual(['m1', 'm2', 'm3', 'm4', 'm5', 'm6'])
    expect(shown[1]).toBe(reacted)
  })

  it('takes the page as it is when an earlier row was removed or its stored row is on the page', () => {
    expect(ids(overlayConcurrentMessageChanges(page, baseline, page))).toEqual(['m3', 'm4', 'm5'])

    const live: ChatMessage = { ...row(4, 'assistant', 'second answer'), id: 'live' }

    expect(ids(overlayConcurrentMessageChanges(page, [live, ...page], [live, ...page]))).toEqual(['m3', 'm4', 'm5'])
  })
})
