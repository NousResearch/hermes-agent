import { describe, expect, it } from 'vitest'

import { toChatMessages } from '@/lib/chat-messages'
import { toRuntimeMessage } from '@/lib/chat-runtime'

import { responseTurnWorkFoldSignature, type StretchWorkFold } from './response-group'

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

const hidden = (content: string, at: number) => ({ role: 'user', content, display_kind: 'hidden', timestamp: at })

function storedFold(...between: string[]) {
  const rows = [
    { role: 'user', content: 'compare the two options', timestamp: 100 },
    call('c1', 101),
    result('c1', 102),
    { role: 'assistant', content: 'ORIGINAL ANSWER', timestamp: 103 },
    ...between.map((content, index) => hidden(content, 700 + index / 10)),
    call('c2', 701),
    result('c2', 702),
    { role: 'assistant', content: 'LATER REPLY', timestamp: 703 }
  ]

  const messages = toChatMessages(rows as never).map(toRuntimeMessage)
  const ids = messages.filter(message => message.role !== 'user').map(message => message.id)
  const signature = responseTurnWorkFoldSignature(messages as never, ids, messages[0]!.id)
  const folds = signature ? (JSON.parse(signature) as StretchWorkFold[]) : []
  const cutoffs: Record<string, number> = Object.assign({}, ...folds.map(fold => fold.cutoffs))

  // The text parts past the fold's cutoff (what it counts as the answer, not work), in order.
  // Prose renders either way; the cutoff decides where the turn's folded work ends.
  return messages.flatMap(message =>
    message.role === 'assistant'
      ? message.content.flatMap((part, index) =>
          part.type === 'text' && index > (cutoffs[message.id] ?? -1) ? [part.text] : []
        )
      : []
  )
}

describe('a stored turn behind a hidden prompt', () => {
  it('keeps the answer before it on screen', () => {
    const heartbeat = '[Heartbeat — recurring instruction, fires every 10m]\nCheck the queue.'

    expect(storedFold(heartbeat)).toEqual(['ORIGINAL ANSWER', 'LATER REPLY'])
    // A recovery nudge the turn appended before any output keeps the boundary its prompt set.
    expect(storedFold(heartbeat, '[System: the reply was cut off; continue.]')).toEqual([
      'ORIGINAL ANSWER',
      'LATER REPLY'
    ])
  })

  it('still folds a recovery nudge into the turn it continues', () => {
    expect(storedFold('[System: the tool call stream was cut; continue.]')).toEqual(['LATER REPLY'])
  })
})
