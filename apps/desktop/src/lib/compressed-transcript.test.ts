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
})
