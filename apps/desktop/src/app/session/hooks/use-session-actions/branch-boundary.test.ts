import { expect, test } from 'vitest'

import { toChatMessages } from '@/lib/chat-messages/hydration'

import { branchThroughRowId, selectMessageBranch } from './branch-boundary'
import { selectBranchMessages } from './utils'

test('branching from a folded assistant bubble keeps through its last durable row, not its first', () => {
  const messages = toChatMessages([
    { row_id: 10, role: 'user', content: 'first question', timestamp: 1 },
    { row_id: 11, role: 'assistant', content: '', tool_calls: [{ id: 'c1', type: 'function', function: { name: 'terminal', arguments: '{}' } }], timestamp: 2 },
    { row_id: 12, role: 'tool', content: 'ran', tool_call_id: 'c1', timestamp: 3 },
    { row_id: 13, role: 'assistant', content: 'first answer', timestamp: 4 },
    { row_id: 14, role: 'user', content: 'later question the branch must leave out', timestamp: 5 },
    { row_id: 15, role: 'assistant', content: 'later answer', timestamp: 6 }
  ] as never)

  const answer = messages.find(message => message.role === 'assistant' && JSON.stringify(message.parts).includes('first answer'))!
  const branch = selectBranchMessages(messages, messages, answer.id)

  expect(branch.map(message => message.content)).toEqual(['first question', 'first answer'])
  expect(branchThroughRowId(branch)).toBe(13)
  // An optimistic bubble with no durable row has no boundary (the adapter refuses it).
  expect(branchThroughRowId([{ content: 'x', role: 'user', source: { id: 'local', role: 'user', parts: [] } }])).toBeUndefined()
})

test('a history-page branch is the full transcript through the clicked row, never its page position', () => {
  const rows = Array.from({ length: 6 }, (_, turn) => [
    { row_id: 100 + turn * 2, role: 'user', content: `question ${turn}`, timestamp: turn * 2 },
    { row_id: 101 + turn * 2, role: 'assistant', content: `answer ${turn}`, timestamp: turn * 2 + 1 }
  ]).flat()

  const transcript = toChatMessages(rows as never)
  const live = toChatMessages(rows.slice(-2) as never)
  // The rail jumped to turn 2: the page starts there, so its bubble's page index is 1.
  const page = toChatMessages(rows.slice(4, 8) as never)
  const clicked = page[1]
  const branch = selectMessageBranch(live, transcript, clicked.id, clicked.rowId ?? null)

  expect(branch.map(message => message.content)).toEqual([
    'question 0',
    'answer 0',
    'question 1',
    'answer 1',
    'question 2',
    'answer 2'
  ])
  expect(branchThroughRowId(branch)).toBe(105)
  // No full transcript, no row, or a row the transcript lacks: nothing, never the live chat or a page prefix.
  expect(selectMessageBranch(live, null, clicked.id, clicked.rowId ?? null)).toEqual([])
  expect(selectMessageBranch(live, transcript, clicked.id, null)).toEqual([])
  expect(selectMessageBranch(live, transcript, clicked.id, 999)).toEqual([])
})
