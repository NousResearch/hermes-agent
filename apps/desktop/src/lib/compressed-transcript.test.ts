import { describe, expect, it } from 'vitest'

import type { ChatMessage } from '@/lib/chat-messages'

import { mergeCompressedTranscript } from './compressed-transcript'

const row = (id: string, role: ChatMessage['role'], text: string, timestamp: number, rowId?: number): ChatMessage => ({
  id,
  role,
  parts: [{ type: 'text', text }],
  timestamp,
  ...(rowId === undefined ? {} : { rowId })
})

const label = (message: ChatMessage) =>
  message.parts
    .map(part => (part.type === 'text' ? part.text : part.type === 'tool-call' ? `tool:${part.toolCallId}` : ''))
    .join('+') + (message.rowId === undefined ? '' : `#${message.rowId}`)

describe('mergeCompressedTranscript', () => {
  it('keeps a repeated prompt with its own turn across the compression boundary', () => {
    const previous = [
      row('p1', 'user', 'start', 100, 1),
      row('p2', 'assistant', 'started', 101, 2),
      row('p3', 'user', 'yes', 200, 3),
      row('p4', 'assistant', 'first yes done', 201, 4),
      row('p5', 'user', 'yes', 203, 5),
      row('p6', 'assistant', 'second yes done', 204, 6)
    ]

    // Compaction replaced rows 3-4 with the summary and kept the second "yes" turn.
    const compressed = [
      row('c1', 'user', 'start', 100, 1),
      row('c2', 'assistant', 'started', 101, 2),
      row('c3', 'user', '[CONTEXT COMPACTION] summary', 300, 7),
      row('c4', 'user', 'yes', 203, 5),
      row('c5', 'assistant', 'second yes done', 204, 6)
    ]

    expect(mergeCompressedTranscript(compressed, previous).map(label)).toEqual([
      'start#1',
      'started#2',
      'yes#3',
      'first yes done#4',
      '[CONTEXT COMPACTION] summary#7',
      'yes#5',
      'second yes done#6'
    ])
  })

  it('renders a live tool reply once when stored history joined its two bubbles', () => {
    const interim: ChatMessage = {
      id: 'live-interim',
      role: 'assistant',
      parts: [{ type: 'tool-call', toolCallId: 'call_9', toolName: 'terminal', args: {}, argsText: '{}' }],
      timestamp: 500.2
    } as ChatMessage

    const previous = [
      row('p1', 'user', 'old prompt', 100, 1),
      row('p2', 'assistant', 'old reply', 101, 2),
      row('live-user', 'user', 'run it', 500),
      interim,
      row('live-final', 'assistant', 'final answer', 500.4)
    ]

    const joined: ChatMessage = {
      id: 'c3',
      role: 'assistant',
      parts: [
        { type: 'tool-call', toolCallId: 'call_9', toolName: 'terminal', args: {}, argsText: '{}' },
        { type: 'text', text: 'final answer' }
      ],
      timestamp: 500.1,
      rowId: 11
    } as ChatMessage

    const compressed = [
      row('c1', 'user', '[CONTEXT COMPACTION] summary', 600, 9),
      row('c2', 'user', 'run it', 500, 10),
      joined
    ]

    expect(mergeCompressedTranscript(compressed, previous).map(label)).toEqual([
      'old prompt#1',
      'old reply#2',
      '[CONTEXT COMPACTION] summary#9',
      'run it#10',
      'tool:call_9+final answer#11'
    ])
  })

  it('renders a long live reply once against its stored copy, stamped after the stream ended', () => {
    // The live reply is stamped when it started streaming (300) and its text when it finished (340);
    // the stored copy carries no live id and the server's end-of-stream time.
    const live: ChatMessage = {
      id: 'live-reply',
      role: 'assistant',
      parts: [{ type: 'text', text: 'a long streamed reply', timestamp: 300, completedAt: 340 }],
      timestamp: 300
    } as ChatMessage

    const previous = [row('p1', 'user', 'old prompt', 100, 1), row('p2', 'user', 'latest', 299.9), live]

    const compressed = [
      row('c1', 'user', '[CONTEXT COMPACTION] summary', 400, 4),
      row('c2', 'user', 'latest', 300.2, 5),
      row('c3', 'assistant', 'a long streamed reply', 340.3, 6)
    ]

    expect(mergeCompressedTranscript(compressed, previous).map(label)).toEqual([
      'old prompt#1',
      '[CONTEXT COMPACTION] summary#4',
      'latest#5',
      'a long streamed reply#6'
    ])
  })

  it('matches a kept turn with its rotated copy after a reload, where the copy has a new row id', () => {
    // A reloaded chat holds the parent's rows; a rotating /compress answers with the child's copies.
    const previous = [
      row('p1', 'user', 'old prompt', 100, 1),
      row('p2', 'assistant', 'old reply', 101, 2),
      row('p3', 'user', 'kept prompt', 200, 3),
      row('p4', 'assistant', 'kept reply', 201, 4)
    ]

    const compressed = [
      row('c1', 'user', '[CONTEXT COMPACTION] summary', 300, 10),
      row('c2', 'user', 'kept prompt', 200, 11),
      row('c3', 'assistant', 'kept reply', 201, 12)
    ]

    expect(mergeCompressedTranscript(compressed, previous).map(label)).toEqual([
      'old prompt#1',
      'old reply#2',
      '[CONTEXT COMPACTION] summary#10',
      'kept prompt#11',
      'kept reply#12'
    ])
  })

  it('keeps a live bubble whose narration repeats the kept bubble but whose tool call it lacks', () => {
    const call = (id: string) => ({ type: 'tool-call', toolCallId: id, toolName: 'terminal', args: {}, argsText: '{}' })

    const kept: ChatMessage = {
      id: 'c2',
      role: 'assistant',
      parts: [{ type: 'text', text: 'Let me check' }, call('call_1')],
      timestamp: 500.1,
      rowId: 11
    } as ChatMessage

    const second: ChatMessage = {
      id: 'live-2',
      role: 'assistant',
      parts: [{ type: 'text', text: 'Let me check' }, call('call_2')],
      timestamp: 520
    } as ChatMessage

    const previous = [
      row('live-user', 'user', 'run it', 500),
      { ...kept, id: 'live-1', rowId: undefined, timestamp: 500.3 } as ChatMessage,
      second
    ]

    const compressed = [row('c1', 'user', 'run it', 500, 10), kept]

    expect(mergeCompressedTranscript(compressed, previous).map(label)).toEqual([
      'run it#10',
      'Let me check+tool:call_1#11',
      'Let me check+tool:call_2'
    ])
  })
})
