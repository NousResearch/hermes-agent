import { describe, expect, it } from 'vitest'

import { type ChatMessage, type ChatMessagePart, chatMessageText, textPart } from '@/lib/chat-messages'

import { overlayConcurrentMessageChanges, preserveLocalPendingTurnMessages } from './utils'

const row = (id: string, role: ChatMessage['role'], text: string, rowId: number, extra: Partial<ChatMessage> = {}) =>
  ({ id, role, parts: [textPart(text)], rowId, ...extra }) as ChatMessage

const call = { type: 'tool-call', toolCallId: 'call-1', toolName: 'terminal', result: 'ok' } as ChatMessagePart

const receipt = (row_ids: number[]) => ({
  complete: true,
  row_ids,
  user_row_id: row_ids[0],
  final_assistant_row_id: row_ids.at(-1)
})

// #168519: a row number no higher than the page's newest is not proof that the page holds the reply.
describe('preserveLocalPendingTurnMessages: a settled reply the page does not hold', () => {
  // A refresh during the turn gave the live bubble its first row's number; the page then read ends at the tool round.
  it('keeps the answer when the page stops at the tool call before it', () => {
    const page = [
      row('s-u', 'user', 'check it', 11),
      row('s-a', 'assistant', '', 12, { parts: [textPart('Checking.'), call] })
    ]

    const live = row('assistant-stream-1', 'assistant', '', 12, {
      pending: false,
      durableComplete: true,
      persistedTurn: receipt([11, 12, 13, 14]),
      parts: [textPart('Checking.'), call, { ...textPart('All phases passed.'), sourceRowId: 14 } as ChatMessagePart]
    })

    const shown = preserveLocalPendingTurnMessages(page, [row('user-1', 'user', 'check it', 11), live])

    const parts = shown.flatMap(message => message.parts).map(part => (part.type === 'text' ? part.text : part.type))

    expect(parts).toEqual(['check it', 'Checking.', 'tool-call', 'All phases passed.'])
  })

  it('leaves a reaction on the narration with it when the answer is split off', () => {
    const liked = [{ emoji: '👍', author: 'user' as const, at: 1 }]
    const reacted = { reactions: liked, reactionRowId: 12 }

    const page = [
      row('s-u', 'user', 'check it', 11),
      row('s-a', 'assistant', '', 12, { parts: [textPart('Checking.'), call], ...reacted })
    ]

    const live = row('assistant-stream-1', 'assistant', '', 12, {
      pending: false,
      durableComplete: true,
      persistedTurn: receipt([11, 12, 13, 14]),
      parts: [textPart('Checking.'), call, { ...textPart('All phases passed.'), sourceRowId: 14 } as ChatMessagePart],
      ...reacted
    })

    const shown = preserveLocalPendingTurnMessages(page, [row('user-1', 'user', 'check it', 11), live])

    expect(shown.map(({ reactions, reactionRowId }) => [reactions, reactionRowId])).toEqual([
      [undefined, undefined],
      [liked, 12],
      [undefined, undefined]
    ])

    const answered = preserveLocalPendingTurnMessages(page, [{ ...live, reactionRowId: 14 }]).at(-1)

    expect([answered?.reactions, answered?.reactionRowId]).toEqual([liked, 14])
  })

  it('draws the tool call once when the turn opened on it and the page read ends there', () => {
    const user = row('s-u', 'user', 'check it', 11)
    const opened = { id: 's-tools', role: 'assistant', parts: [call] } as ChatMessage

    const live = row('assistant-stream-1', 'assistant', '', 13, {
      pending: false,
      durableComplete: true,
      persistedTurn: receipt([11, 12, 13]),
      parts: [call, { ...textPart('All phases passed.'), sourceRowId: 13 } as ChatMessagePart]
    })

    const shown = overlayConcurrentMessageChanges([user, opened], [user], [user, live])

    expect(shown.flatMap(message => message.parts)).toEqual([...user.parts, call, live.parts[1]])
  })

  it('keeps a missing answer in its own place, before the turns that followed it', () => {
    const page = [
      row('s-u1', 'user', 'first', 8),
      row('s-u2', 'user', 'second', 11),
      row('s-a2', 'assistant', 'second answer', 12)
    ]

    const live = row('assistant-stream-1', 'assistant', 'first answer', 10, { pending: false, durableComplete: true })
    const shown = preserveLocalPendingTurnMessages(page, [row('user-1', 'user', 'first', 8), live])

    expect(shown.map(chatMessageText)).toEqual(['first', 'first answer', 'second', 'second answer'])
  })
})
