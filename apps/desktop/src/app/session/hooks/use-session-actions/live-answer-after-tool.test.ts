import { describe, expect, it } from 'vitest'

import { type ChatMessage, type ChatMessagePart, chatMessageText } from '@/lib/chat-messages'

import { overlayConcurrentMessageChanges, preserveLocalPendingTurnMessages } from './utils'

// A socket drop during the answer after a tool call: the live turn sealed its
// narration into one bubble and streams the answer in a second that opens on
// the tool call, while history folds narration, tool and answer into one.

const msg = (id: string, role: ChatMessage['role'], text: string, extra: Partial<ChatMessage> = {}): ChatMessage =>
  ({ id, role, parts: [{ type: 'text', text }], ...extra }) as ChatMessage

describe('preserveLocalPendingTurnMessages', () => {
  // A reconnect resume can read the committed reply before the turn's
  // message.complete arrives: the answer bubble after the tool is still pending.
  const foldedReply = {
    id: '23-assistant',
    role: 'assistant' as const,
    parts: [
      { type: 'text' as const, text: 'narrating before the drop' },
      { type: 'tool-call' as const, toolCallId: 'call-1', toolName: 'terminal', result: 'ok' },
      { type: 'text' as const, text: 'answer across the drop' }
    ]
  }

  const liveTurn = (answerParts: ChatMessagePart[]) => [
    msg('user-local', 'user', 'across a drop'),
    msg('assistant-stream-1', 'assistant', 'narrating before the drop', { pending: false, interim: true }),
    {
      id: 'assistant-stream-2',
      role: 'assistant',
      parts: [{ type: 'tool-call', toolCallId: 'call-1', toolName: 'terminal', result: 'ok' }, ...answerParts],
      pending: true
    } as ChatMessage
  ]

  it('retires a still-pending answer after a tool once its fold committed that answer', () => {
    const next = [msg('22-user', 'user', 'across a drop', { rowId: 22 }), { ...foldedReply, rowId: 23 }]
    const previous = liveTurn([{ type: 'text', text: 'answer across' }])

    expect(preserveLocalPendingTurnMessages(next, previous).map(message => message.id)).toEqual([
      '22-user',
      '23-assistant'
    ])
  })

  it('keeps a still-pending tool bubble whose answer the fold has not committed', () => {
    const next = [
      msg('22-user', 'user', 'across a drop', { rowId: 22 }),
      { ...foldedReply, parts: foldedReply.parts.slice(0, 2), rowId: 23 }
    ]

    const previous = liveTurn([{ type: 'text', text: 'answer across' }])

    expect(preserveLocalPendingTurnMessages(next, previous).map(message => message.id)).toContain('assistant-stream-2')
  })
})

describe('overlayConcurrentMessageChanges', () => {
  it('does not mistake tool narration for a settled answer that opens with the same words', () => {
    const prompt = msg('1-user', 'user', 'check it', { rowId: 1 })
    const tool = {
      type: 'tool-call',
      toolName: 'read_file',
      toolCallId: 'call-1',
      args: {},
      argsText: '{}',
      result: 'ok'
    } as const
    const narration = msg('2-assistant', 'assistant', '', {
      rowId: 2,
      parts: [{ type: 'text', text: 'Checked.' }, tool]
    })
    const live = msg('assistant-stream-1', 'assistant', '', {
      pending: false,
      rowId: 2,
      persistedTurn: { complete: true, row_ids: [1, 2, 3, 4], user_row_id: 1, final_assistant_row_id: 4 },
      parts: [tool, { type: 'text', text: 'Checked. No issues found.', sourceRowId: 4 }]
    })

    const rows = overlayConcurrentMessageChanges([prompt, narration], [prompt], [prompt, live])

    expect(rows.flatMap(row => row.parts)).toEqual([...prompt.parts, ...narration.parts, live.parts[1]])
    expect(rows.map(row => row.rowId)).toEqual([1, 2, 4])
  })

  // The same race while the reply still streams: the narration sealed into its
  // own bubble, so the live answer row opens on the tool call and its text is
  // only the answer, never a prefix of the folded bubble's.
  it('places a still-streaming answer after a tool on the folded bubble that committed it', () => {
    const tool = {
      type: 'tool-call',
      toolCallId: 'call-1',
      toolName: 'terminal',
      args: {},
      argsText: '{}',
      result: 'ok'
    }

    const answer = (text: string) =>
      ({
        id: 'assistant-stream-1-3',
        role: 'assistant',
        pending: true,
        parts: [tool, { type: 'text', text }]
      }) as ChatMessage

    const baseline = [
      msg('user-optimistic', 'user', 'prompt b'),
      msg('assistant-stream-1-2', 'assistant', 'A2i checking', { pending: false, interim: true }),
      answer('A2 ')
    ]

    const folded = msg('4-assistant', 'assistant', '', {
      rowId: 4,
      parts: [{ type: 'text', text: 'A2i checking' }, tool, { type: 'text', text: 'A2 finished while away' }]
    } as Partial<ChatMessage>)

    const overlaid = overlayConcurrentMessageChanges(
      [msg('3-user', 'user', 'prompt b', { rowId: 3 }), folded],
      baseline,
      [baseline[0], baseline[1], answer('A2 finished')]
    )

    expect(overlaid.map(message => [message.id, chatMessageText(message)])).toEqual([
      ['3-user', 'prompt b'],
      ['assistant-stream-1-3', chatMessageText(folded)]
    ])
  })
})
