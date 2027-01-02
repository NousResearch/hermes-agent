import { describe, expect, it } from 'vitest'

import type { ChatMessage } from '@/lib/chat-messages'

import { reconcileResumeMessages } from './utils'

const user = (id: string, text: string): ChatMessage => ({
  id,
  parts: [{ type: 'text', text }],
  role: 'user'
})

/**
 * Switching away from a running session and back re-hydrates it from
 * `session.activate`, whose transcript is TEXT-ONLY for the live turn (the
 * gateway's `inflight` projection carries `user`/`assistant` strings, nothing
 * structural). The renderer's cached state is the only carrier of the turn's
 * tool calls and reasoning, so reconcile must not drop them.
 */
describe('reconcileResumeMessages — structural parts on a mid-turn switch', () => {
  it('keeps tool-call parts the authoritative text-only row cannot carry', () => {
    const cached: ChatMessage[] = [
      user('u1', 'read the config'),
      {
        id: 'a1',
        parts: [
          { type: 'reasoning', text: 'I should read the file first.' },
          { type: 'tool-call', toolCallId: 'call-1', toolName: 'read_file', result: 'contents' },
          { type: 'text', text: 'Reading it now' }
        ],
        role: 'assistant'
      }
    ]

    // What activate returns mid-turn: the same rows, but flattened to text and
    // one delta further along, so the text no longer matches the cached copy.
    const authoritative: ChatMessage[] = [
      user('u1', 'read the config'),
      { id: 'a1', parts: [{ type: 'text', text: 'Reading it now — found the key' }], role: 'assistant' }
    ]

    const [, assistant] = reconcileResumeMessages(authoritative, cached)

    expect(assistant.parts.filter(p => p.type === 'tool-call')).toHaveLength(1)
    expect(assistant.parts.filter(p => p.type === 'reasoning')).toHaveLength(1)
    // The newer authoritative text still wins.
    expect(assistant.parts.filter(p => p.type === 'text').at(-1)).toMatchObject({
      text: 'Reading it now — found the key'
    })
  })

  it('does not duplicate tool calls the authoritative row already carries', () => {
    const cached: ChatMessage[] = [
      {
        id: 'a1',
        parts: [{ type: 'tool-call', toolCallId: 'call-1', toolName: 'read_file', result: 'contents' }],
        role: 'assistant'
      }
    ]

    const authoritative: ChatMessage[] = [
      {
        id: 'a1',
        parts: [
          { type: 'tool-call', toolCallId: 'call-1', toolName: 'read_file', result: 'contents' },
          { type: 'text', text: 'done' }
        ],
        role: 'assistant'
      }
    ]

    const [assistant] = reconcileResumeMessages(authoritative, cached)

    expect(assistant.parts.filter(p => p.type === 'tool-call')).toHaveLength(1)
  })

  it('keeps live-tail structure when the flat dump is not a strict text extension', () => {
    // Mid-turn sandwich path: cache holds reasoning/tools; resume returns a
    // longer non-extending dump. Structure source must be live-tail.
    const cached: ChatMessage[] = [
      {
        id: 'assistant-stream-1',
        pending: true,
        parts: [
          { type: 'reasoning', text: 'thinking about tools' },
          { type: 'tool-call', toolCallId: 'c1', toolName: 'terminal', args: {} },
          { type: 'text', text: 'partial' }
        ],
        role: 'assistant'
      }
    ]

    const authoritative: ChatMessage[] = [
      {
        id: 'assistant-stream-1',
        pending: true,
        parts: [{ type: 'text', text: 'thinking about tools\nRan terminal\npartial and more dump' }],
        role: 'assistant'
      }
    ]

    const [assistant] = reconcileResumeMessages(authoritative, cached)

    expect(assistant.parts.some(part => part.type === 'reasoning')).toBe(true)
    expect(assistant.parts.some(part => part.type === 'tool-call')).toBe(true)
    expect(assistant.parts.filter(part => part.type === 'text').map(part => ('text' in part ? part.text : ''))).toEqual(
      ['partial']
    )
  })

  it('does not graft historical structure onto a live text-only row after compression rewrote ordinals', () => {
    // Previous cache still has a completed structured assistant at ordinal 0.
    // Resume after compression returns a new live text-only assistant at the
    // same role ordinal for an unrelated turn — must not inherit foreign parts.
    const cached: ChatMessage[] = [
      {
        id: 'old-assistant',
        parts: [
          { type: 'reasoning', text: 'old thinking' },
          { type: 'tool-call', toolCallId: 'old-call', toolName: 'terminal', args: {} },
          { type: 'text', text: 'old answer' }
        ],
        role: 'assistant'
      }
    ]

    const authoritative: ChatMessage[] = [
      {
        id: 'assistant-stream-runtime-1',
        pending: true,
        parts: [{ type: 'text', text: 'brand new partial' }],
        role: 'assistant'
      }
    ]

    const [assistant] = reconcileResumeMessages(authoritative, cached)

    expect(assistant.parts.some(part => part.type === 'reasoning')).toBe(false)
    expect(assistant.parts.some(part => part.type === 'tool-call')).toBe(false)
    expect(assistant.parts).toEqual([{ type: 'text', text: 'brand new partial' }])
  })
})

describe('reconcileResumeMessages — where a reaction on a joined reply goes', () => {
  const tool = { type: 'tool-call' as const, toolCallId: 'call-1', toolName: 'terminal', result: 'ok' }
  const text = (value: string) => ({ type: 'text' as const, text: value })

  const stored = (target?: number): ChatMessage => ({
    id: 'stored',
    parts: [text('Let me check.'), tool, text('All green.')],
    reactionRowId: target,
    role: 'assistant',
    rowId: 2
  })

  it('keeps the answer row when the copy streamed in this window stays on screen', () => {
    const live: ChatMessage = {
      id: 'assistant-stream-s',
      parts: [text('Let me check. All green. Nothing to do.')],
      pending: true,
      role: 'assistant'
    }

    const [kept] = reconcileResumeMessages([stored(4)], [live])

    expect(kept).toMatchObject({ id: 'assistant-stream-s', reactionRowId: 4, rowId: 2 })
  })

  it('never takes it from a cached reply that is stored elsewhere, nor over a fresh one', () => {
    expect(reconcileResumeMessages([{ ...stored(), rowId: 12 }], [stored(4)])[0].reactionRowId).toBeUndefined()
    expect(reconcileResumeMessages([stored(6)], [stored(4)])[0].reactionRowId).toBe(6)
  })
})
