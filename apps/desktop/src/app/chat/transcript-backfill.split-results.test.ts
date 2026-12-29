import { describe, expect, it } from 'vitest'

import { type ChatMessage, toChatMessages } from '@/lib/chat-messages'

import { graftRefreshedTailOntoBackfill, mergeOlderTranscriptPage } from './transcript-backfill'

const prompt = { id: 1, role: 'user' as const, content: 'check', timestamp: 1 }
const call = {
  id: 2,
  role: 'assistant' as const,
  content: '',
  timestamp: 2,
  tool_calls: [{ id: 'tc', function: { name: 'terminal', arguments: '{"command":"date"}' } }]
}
const result = {
  id: 3,
  role: 'tool' as const,
  tool_call_id: 'tc',
  tool_name: 'terminal',
  content: 'preview',
  content_truncated: true,
  content_bytes: 3000,
  timestamp: 3
}
const reply = { id: 4, role: 'assistant' as const, content: 'done', timestamp: 4 }

const calls = (messages: ChatMessage[]) => messages.flatMap(m => m.parts.filter(p => p.type === 'tool-call'))
const span = (messages: ChatMessage[]) => messages.reduce((total, m) => total + (m.serverRowSpan ?? 1), 0)

describe('a stored tool result at the start of the mounted page', () => {
  it('joins the result to its call on Show earlier, including after a tail refresh', () => {
    const older = toChatMessages([prompt, call])
    const tail = toChatMessages([result, reply])
    const whole = toChatMessages([prompt, call, result, reply])
    const backfilled = mergeOlderTranscriptPage(tail, older)
    const refreshed = graftRefreshedTailOntoBackfill(toChatMessages([result, reply]), backfilled)

    for (const messages of [backfilled, refreshed]) {
      expect(calls(messages)).toEqual(calls(whole))
      expect(span(messages)).toBe(span(whole))
    }
    expect(calls(older)[0]).not.toHaveProperty('result')
    expect(calls(tail)[0].unpairedStoredToolResult).toBe(true)
  })

  it('keeps the result row in the paging offset when the result was a standalone card', () => {
    const next = { ...prompt, id: 4, timestamp: 4 }
    const rows = [prompt, call, { ...result, content: 'false', content_truncated: false }, next]
    const older = toChatMessages(rows.slice(0, 2))
    const tail = toChatMessages(rows.slice(2))
    const merged = mergeOlderTranscriptPage(tail, older)

    expect(calls(merged)).toEqual(calls(toChatMessages(rows)))
    expect(span(merged)).toBe(rows.length)
    expect(graftRefreshedTailOntoBackfill(tail, merged)).toEqual(merged)
  })

  it('does not link a reused call id across a user message', () => {
    const older = toChatMessages([prompt, call])
    const tail = toChatMessages([{ ...prompt, id: 5 }, result, reply])

    expect(mergeOlderTranscriptPage(tail, older)).toEqual([...older, ...tail])
  })

  it('pairs out-of-order results by call id, not by position', () => {
    const parallel = { ...call, tool_calls: [...call.tool_calls, { ...call.tool_calls[0], id: 'tc-2' }] }
    const second = { ...result, id: 5, tool_call_id: 'tc-2', content: 'second' }
    const rows = [prompt, parallel, second, result, reply]
    const merged = mergeOlderTranscriptPage(toChatMessages(rows.slice(2)), toChatMessages(rows.slice(0, 2)))

    expect(calls(merged)).toEqual(calls(toChatMessages(rows)))
    expect(span(merged)).toBe(rows.length)
  })

  it.each([true, false])('keeps distinct same-time results for a reused id (preview: %s)', truncated => {
    const first = { ...result, content_truncated: truncated }
    const older = toChatMessages([prompt, call, first])
    const tail = toChatMessages([{ ...first, id: 5, content: 'different' }, reply])

    expect(mergeOlderTranscriptPage(tail, older)).toEqual([...older, ...tail])
  })

  it('treats a background wake-up on either side of the cut as a new turn', () => {
    const wake = { ...prompt, id: 5, display_kind: 'process_complete' as const, content: 'Background Process Finished' }
    const rows = [prompt, call, wake, result, reply]

    for (const cut of [2, 3]) {
      const older = toChatMessages(rows.slice(0, cut))
      const tail = toChatMessages(rows.slice(cut))
      expect([...older, ...tail].some(message => message.asyncResultKind === 'process')).toBe(true)
      expect(mergeOlderTranscriptPage(tail, older)).toEqual([...older, ...tail])
    }
  })

  it('matches the remaining invocation even if the renderer renamed its reused id', () => {
    const older = toChatMessages([prompt, call, result, { ...call, id: 5, timestamp: 5 }])
    const tail = toChatMessages([{ ...result, id: 6, timestamp: 6, content: 'second' }, reply])
    const merged = mergeOlderTranscriptPage(tail, older)

    expect(calls(older)[1].toolCallId).not.toBe('tc')
    expect(calls(merged).map(part => part.result)).toEqual(['preview', 'second'])
    expect(calls(graftRefreshedTailOntoBackfill(tail, merged))).toEqual(calls(merged))
  })

  it('leaves two unresolved calls with the same producer id ambiguous', () => {
    const older = toChatMessages([prompt, call, { ...call, id: 5, timestamp: 5 }])
    const tail = toChatMessages([result, reply])

    expect(mergeOlderTranscriptPage(tail, older)).toEqual([...older, ...tail])
  })

  it('keeps unrelated empty messages when an orphan result is removed', () => {
    const empty: ChatMessage = { id: 'empty', role: 'assistant', parts: [] }
    const tail = [...toChatMessages([result, reply]), empty]

    expect(mergeOlderTranscriptPage(tail, toChatMessages([prompt, call]))).toContain(empty)
  })

  it('uses the actual prepend seam when the fetched page overlaps the first result', () => {
    const tail = toChatMessages([result, reply])
    const older = toChatMessages([prompt, call, result])
    const merged = mergeOlderTranscriptPage(tail, older)

    expect(calls(merged)).toEqual(calls(toChatMessages([prompt, call, result, reply])))
    expect(span(merged)).toBe(4)
  })

  it('stops at a hidden turn but still joins its own pending call', () => {
    const hidden = { ...prompt, id: 5, content: 'background', display_kind: 'hidden' as const }
    const older = toChatMessages([prompt, call])
    const after = toChatMessages([hidden, result, reply])
    expect(after[0].afterHiddenPrompt).toBe(true)
    expect(mergeOlderTranscriptPage(after, older)).toEqual([...older, ...after])

    const other = { ...call, id: 6, tool_calls: [{ ...call.tool_calls[0], id: 'later' }] }
    const prefix = toChatMessages([prompt, call, hidden, other])
    const tail = toChatMessages([result, { ...result, id: 7, tool_call_id: 'later' }, reply])
    const parts = calls(mergeOlderTranscriptPage(tail, prefix))
    expect(parts[0]).not.toHaveProperty('result')
    expect(parts[1]).toMatchObject({ toolCallId: 'later', result: 'preview' })
    expect(parts[2]).toMatchObject({ toolCallId: 'tc', unpairedStoredToolResult: true })
  })

  it('only drops the same legacy result on a repeat read of its anchored reply', () => {
    const legacy = { ...result, id: undefined, content_truncated: false, content: '{"done":true}' }
    const tail = () => toChatMessages([legacy, reply])
    const merged = mergeOlderTranscriptPage(tail(), toChatMessages([prompt, call]))
    const refreshed = graftRefreshedTailOntoBackfill(tail(), merged)

    expect(calls(merged)).toHaveLength(1)
    expect(calls(refreshed)).toEqual(calls(merged))
    expect(span(refreshed)).toBe(4)
    const changed = toChatMessages([{ ...legacy, content: 'other' }, reply])
    expect(calls(graftRefreshedTailOntoBackfill(changed, merged))).toHaveLength(2)
    const next = toChatMessages([legacy, { ...reply, id: 9 }])
    expect(calls(mergeOlderTranscriptPage(next, merged.slice(0, -1)))).toHaveLength(2)
  })

  it('keeps the stop marker when the result was the entire interrupted bubble', () => {
    const stopped = { ...reply, content: '', display_metadata: '{"interrupted":true}' }
    const next = { ...prompt, id: 5, timestamp: 5 }
    const rows = [prompt, call, result, stopped, next]
    const tail = toChatMessages(rows.slice(2))
    const merged = mergeOlderTranscriptPage(tail, toChatMessages(rows.slice(0, 2)))

    expect(tail[0].interrupted).toBe(true)
    expect(merged.map(m => m.interrupted)).toEqual(toChatMessages(rows).map(m => m.interrupted))
    expect(graftRefreshedTailOntoBackfill(tail, merged)).toEqual(merged)
  })

  it('does not turn a stray Todo result into the output of a terminal call with the same id', () => {
    const older = toChatMessages([prompt, call])
    const tail = toChatMessages([{ ...result, tool_name: 'todo' }, reply])
    expect(mergeOlderTranscriptPage(tail, older)).toEqual([...older, ...tail])
  })

  it('only pairs a Todo result with a Todo call in the adjacent assistant message', () => {
    const todo = { ...call, tool_calls: [{ id: 'tc', function: { name: 'todo_list', arguments: '{}' } }] }
    const older = toChatMessages([prompt, todo])
    const tail = toChatMessages([{ ...result, tool_name: 'todo' }, reply])
    expect(calls(mergeOlderTranscriptPage(tail, older))).toHaveLength(1)

    const separated = toChatMessages([prompt, todo, { ...prompt, id: 8, role: 'system' as const }])
    expect(separated.at(-1)?.role).toBe('system')
    expect(mergeOlderTranscriptPage(tail, separated)).toEqual([...separated, ...tail])
  })
})
