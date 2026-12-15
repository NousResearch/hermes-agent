import { describe, expect, it } from 'vitest'

import { toChatMessages } from '@/lib/chat-messages'
import { toRuntimeMessage } from '@/lib/chat-runtime'

import { responseTurnWorkFoldSignature } from './response-group'
import type { TurnWorkFold } from './turn-work-fold'

// HADESK-858: a reply's turn ends, then a turn whose prompt no client paints (a muted notice's
// wake, a heartbeat, a goal control: stored `display_kind=hidden`) runs in the same chat. Read
// back from stored history, both replies share one response, and the fold took the earlier
// answer as work: the reader saw it replaced by the later turn's reply, across every reload.
const call = (id: string, at: number) => ({
  role: 'assistant',
  content: null,
  timestamp: at,
  tool_calls: [{ id, type: 'function', function: { name: 'terminal', arguments: '{"command":"ls"}' } }]
})

const result = (id: string, at: number) => ({
  role: 'tool',
  tool_call_id: id,
  tool_name: 'terminal',
  content: '{"output":"ok","exit_code":0}',
  timestamp: at
})

function storedFold(prompt: string) {
  const rows = [
    { role: 'user', content: 'compare the two options', timestamp: 100 },
    call('c1', 101),
    result('c1', 102),
    { role: 'assistant', content: 'ORIGINAL ANSWER', timestamp: 103 },
    { role: 'user', content: prompt, display_kind: 'hidden', timestamp: 700 },
    call('c2', 701),
    result('c2', 702),
    { role: 'assistant', content: 'LATER REPLY', timestamp: 703 }
  ]

  const messages = toChatMessages(rows as never).map(toRuntimeMessage)
  const ids = messages.filter(message => message.role !== 'user').map(message => message.id)
  const signature = responseTurnWorkFoldSignature(messages as never, ids, messages[0]!.id)
  const fold = signature ? (JSON.parse(signature) as TurnWorkFold) : null

  // The text parts the fold leaves on screen, in order.
  return messages.flatMap(message =>
    message.role === 'assistant'
      ? message.content.flatMap((part, index) =>
          part.type === 'text' && index > (fold?.cutoffs[message.id] ?? -1) ? [part.text] : []
        )
      : []
  )
}

describe('a stored turn behind a hidden prompt', () => {
  it('keeps the answer before it on screen', () => {
    expect(storedFold('[Heartbeat — recurring instruction, fires every 10m]\nCheck the queue.')).toEqual([
      'ORIGINAL ANSWER',
      'LATER REPLY'
    ])
  })

  it('still folds a recovery nudge into the turn it continues', () => {
    expect(storedFold('[System: the tool call stream was cut; continue.]')).toEqual(['LATER REPLY'])
  })
})
