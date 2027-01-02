import { describe, expect, it } from 'vitest'

import type { MessageReaction, SessionMessage } from '@/types/hermes'

import { type ChatMessage, toChatMessages } from './chat-messages'

const reactionRowId = (reply: ChatMessage) => reply.reactionRowId ?? reply.rowId

const liked: MessageReaction = { emoji: '👍', author: 'user', at: 100 }
const seen: MessageReaction = { emoji: '👀', author: 'agent', at: 101 }

const call = (id: string) => [{ id, type: 'function', function: { name: 'terminal', arguments: '{}' } }]

/** Narration, a tool round, then the answer: three stored rows, one bubble on read. */
function foldedTurn(onNarration: MessageReaction[], onAnswer: MessageReaction[]): SessionMessage[] {
  const meta = (reactions: MessageReaction[]) => (reactions.length ? { display_metadata: { reactions } } : {})

  return [
    { id: 1, role: 'user', content: 'look it up', timestamp: 1 },
    { id: 2, role: 'assistant', content: 'Looking.', timestamp: 2, tool_calls: call('call-1'), ...meta(onNarration) },
    { id: 3, role: 'tool', content: 'ok', tool_call_id: 'call-1', timestamp: 3 },
    { id: 4, role: 'assistant', content: 'The answer is 4.', timestamp: 4, ...meta(onAnswer) }
  ]
}

const reply = (rows: SessionMessage[]) => {
  const replies = toChatMessages(rows).filter(message => message.role === 'assistant')

  expect(replies).toHaveLength(1)

  return replies[0]
}

// A tapback on a live answer is stored on its newest row (`message.react` resolves `newest_role`).
// Reading the chat again folds that row into the turn's tool bubble.
describe('reactions on a reply folded into its tool bubble', () => {
  it('keeps the reactions stored on the answer row', () => {
    expect(reply(foldedTurn([], [liked, seen])).reactions).toEqual([liked, seen])
  })

  it('keeps the reaction when the answer follows a separate tool-only row', () => {
    const rows: SessionMessage[] = [
      { id: 1, role: 'user', content: 'wake', display_kind: 'hidden', timestamp: 1 },
      { id: 2, role: 'assistant', content: '', timestamp: 2, tool_calls: call('call-1') },
      { id: 3, role: 'tool', content: 'ok', tool_call_id: 'call-1', timestamp: 3 },
      { id: 4, role: 'assistant', content: 'A long finding.', timestamp: 4 },
      { id: 5, role: 'assistant', content: '', timestamp: 5, tool_calls: call('call-2') },
      { id: 6, role: 'tool', content: 'ok', tool_call_id: 'call-2', timestamp: 6 },
      { id: 7, role: 'assistant', content: 'Shall I do it?', timestamp: 7, display_metadata: { reactions: [liked] } }
    ]

    expect(reply(rows).reactions).toEqual([liked])
  })

  it('shows one reaction per author, the newest, when several folded rows carry one', () => {
    const older: MessageReaction = { emoji: '👎', author: 'user', at: 50 }

    expect(reply(foldedTurn([older], [liked])).reactions).toEqual([liked])
    expect(reply(foldedTurn([liked], [older])).reactions).toEqual([liked])
  })
})

// The backend toggles one row. Addressing another row of the same bubble would add a second 👍
// instead of changing the first, and whoever listens for reactions would act twice.
describe('the row a tapback on a folded reply addresses', () => {
  it('is the answer, as for the same reply before the chat was read again', () => {
    expect(reactionRowId(reply(foldedTurn([], [])))).toBe(4)
    expect(reactionRowId(reply(foldedTurn([], [liked, seen])))).toBe(4)
  })

  it('is the row that already holds the reaction the user sees', () => {
    expect(reactionRowId(reply(foldedTurn([liked], [])))).toBe(2)
    expect(reactionRowId(reply(foldedTurn([liked], [seen])))).toBe(2)
  })
})
