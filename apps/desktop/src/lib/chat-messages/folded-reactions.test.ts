import { expect, it } from 'vitest'

import { toRuntimeMessage } from '@/lib/chat-runtime'
import type { SessionMessage } from '@/types/hermes'

import { toChatMessages } from '.'

const heart = { at: 1, author: 'user', emoji: '❤️' }
const thumb = { at: 2, author: 'agent', emoji: '👍' }

/** A reply that spoke, used a tool and spoke again: rows 2, 3 and 4 make one message. */
function reply(first: object[], last: object[]) {
  const [, message] = toChatMessages([
    { content: 'q', id: 1, role: 'user' },
    {
      content: 'Let me check.',
      display_metadata: { reactions: first },
      id: 2,
      role: 'assistant',
      tool_calls: [{ function: { arguments: '{}', name: 'terminal' }, id: 'c1', type: 'function' }]
    },
    { content: 'ok', id: 3, role: 'tool', tool_call_id: 'c1' },
    { content: 'Everything is green.', display_metadata: { reactions: last }, id: 4, role: 'assistant' }
  ] as unknown as SessionMessage[])

  const custom = toRuntimeMessage(message).metadata?.custom as {
    reactionRowId?: number
    reactions?: { emoji: string }[]
    rowId?: number
  }

  return {
    emoji: custom.reactions?.map(reaction => reaction.emoji),
    goesTo: custom.reactionRowId ?? custom.rowId,
    rowId: custom.rowId
  }
}

it('shows a reaction stored on the answer after a tool call, and takes it back there', () => {
  expect(reply([], [heart])).toEqual({ emoji: ['❤️'], goesTo: 4, rowId: 2 })
})

it('takes a reaction stored on the first row back from that row', () => {
  expect(reply([heart], [])).toEqual({ emoji: ['❤️'], goesTo: 2, rowId: 2 })
  expect(reply([heart], [thumb])).toEqual({ emoji: ['❤️', '👍'], goesTo: 2, rowId: 2 })
})

it('sends a first reaction to the answer, the text the model is told about', () => {
  expect(reply([], [])).toEqual({ emoji: undefined, goesTo: 4, rowId: 2 })
})
