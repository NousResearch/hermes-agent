import { act, cleanup } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { overlayConcurrentMessageChanges } from '@/app/session/hooks/use-session-actions/utils'
import { type ChatMessage, chatMessageText, renderMediaTags, toChatMessages } from '@/lib/chat-messages'
import { createClientSessionState } from '@/lib/chat-runtime'

import { renderMessageStream } from './test-harness'
import { STREAM_DELTA_FLUSH_MS } from './utils'

// transcript-integrity "ws drop + reconnect": the re-resume page stores the
// whole reply and the live row adopts it while the stream's tail is still on
// the wire (one delta already queued, one in flight). Those deltas are already
// in the adopted body; the completion that would repair a doubled tail can be
// lost to the same reconnect.
const SID = 'committed-reply-tail'
const TURN = 'turn-a8'
const REPLY = 'A8 survives the drop'

const prompt: ChatMessage = { id: 'user-optimistic', role: 'user', parts: [{ type: 'text', text: 'U8 across a drop' }] }

const page: ChatMessage[] = [
  { id: '16-user', role: 'user', rowId: 16, parts: [{ type: 'text', text: 'U8 across a drop' }] } as ChatMessage,
  { id: '17-assistant', role: 'assistant', rowId: 17, parts: [{ type: 'text', text: REPLY, sourceRowId: 17 }] }
]

describe('a live row that adopted the stored reply', () => {
  afterEach(() => {
    cleanup()
    vi.useRealTimers()
  })

  const harness = () => {
    vi.useFakeTimers()
    const states = new Map([[SID, { ...createClientSessionState(), messages: [prompt] }]])
    const stream = renderMessageStream(SID, { states })

    const send = (type: string, payload: Record<string, unknown>) =>
      act(() => stream.handleEvent({ payload, session_id: SID, type: type as never }))

    const delta = (text: string, offset: number) => send('message.delta', { offset, segment: 0, text, turn_id: TURN })
    const flush = () => act(async () => void (await vi.advanceTimersByTimeAsync(STREAM_DELTA_FLUSH_MS + 10)))

    const reconnect = (pageMessages: ChatMessage[], baseline: ChatMessage[]) =>
      states.set(SID, {
        ...stream.state(),
        messages: overlayConcurrentMessageChanges(pageMessages, baseline, stream.state().messages)
      })

    const replies = () =>
      stream
        .state()
        .messages.filter(message => message.role === 'assistant')
        .map(chatMessageText)

    return { delta, flush, reconnect, replies, send, stream }
  }

  it('draws its late tail deltas once when the completion never arrives', async () => {
    const { delta, flush, reconnect, replies, send, stream } = harness()

    await send('message.start', { turn_id: TURN })
    await delta('A8 ', 0)
    await flush()
    const baseline = stream.state().messages
    await delta('survives the', 3)
    await flush()
    await delta(' dr', 15)

    reconnect(page, baseline)

    await delta('op', 18)
    await flush()

    expect(replies()).toEqual([REPLY])
  })

  // The reconnect can lose a chunk the stored body already holds: the next one
  // lands past the gap, inside the adopted text, and must not be drawn again.
  it('drops a late chunk inside the adopted reply after a lost one', async () => {
    const { delta, flush, reconnect, replies, send, stream } = harness()

    await send('message.start', { turn_id: TURN })
    await delta('A8 ', 0)
    await flush()
    const baseline = stream.state().messages
    await delta('survives the', 3)
    await flush()

    reconnect(page, baseline)

    // ' dr' at offset 15 is lost to the reconnect.
    await delta('op', 18)
    await flush()

    expect(replies()).toEqual([REPLY])

    await delta(' now', 20)
    await flush()

    expect(replies()).toEqual([`${REPLY} now`])
  })

  // The stored reply renders its MEDIA tag as a file card; the stream still
  // sends the raw tag, which must be recognised as the adopted text.
  it('draws an adopted attachment once when its raw MEDIA tag arrives late', async () => {
    const { delta, flush, reconnect, replies, send, stream } = harness()
    const raw = 'Here is MEDIA:/tmp/report.pdf'

    const mediaPage = toChatMessages([
      { role: 'user', content: 'U8 across a drop', row_id: 16, timestamp: 1 },
      { role: 'assistant', content: raw, row_id: 17, timestamp: 2 }
    ] as never)

    await send('message.start', { turn_id: TURN })
    await delta('Here ', 0)
    await flush()
    const baseline = stream.state().messages
    await delta('is ', 5)
    await flush()

    reconnect(mediaPage, baseline)

    await delta('MEDIA:/tmp/report.pdf', 8)
    await flush()

    expect(replies()).toEqual([renderMediaTags(raw)])
  })

  // Regression for #179022: when the stored reply and raw stream disagree on
  // boundary whitespace (e.g. `\n\n` vs `\n`, or extra trailing whitespace),
  // adopting the stored tail must not overshoot `storedTail.end` and slice the
  // first 1–2 characters off the following sentence.
  it('keeps the leading characters of the next sentence when trailing boundary whitespace differs', async () => {
    const { delta, flush, reconnect, replies, send, stream } = harness()
    const storedPage: ChatMessage[] = [
      page[0],
      {
        id: '17-assistant',
        role: 'assistant',
        rowId: 17,
        parts: [{ type: 'text', text: 'Result.\nFinished.', sourceRowId: 17 }]
      }
    ]

    await send('message.start', { turn_id: TURN })
    await delta('Result.', 0)
    await flush()
    const baseline = stream.state().messages
    await delta('\n\n', 7)
    await flush()

    reconnect(storedPage, baseline)

    await delta('Finished.', 9)
    await delta(' Morning! One note.', 18)
    await flush()

    expect(replies()).toEqual(['Result.\nFinished. Morning! One note.'])
  })

  it('never slices unmatched leading characters when the stored reply holds extra boundary newlines', async () => {
    const { delta, flush, reconnect, replies, send, stream } = harness()
    const storedPage: ChatMessage[] = [
      page[0],
      {
        id: '17-assistant',
        role: 'assistant',
        rowId: 17,
        parts: [{ type: 'text', text: 'Result.\n\nWorld! ', sourceRowId: 17 }]
      }
    ]

    await send('message.start', { turn_id: TURN })
    await delta('Result.', 0)
    await flush()
    const baseline = stream.state().messages
    await delta('\n', 7)
    await flush()

    reconnect(storedPage, baseline)

    // Wire only sent one newline before "World! ", so offset 8..15 is "World! "
    // and offset 15 is the next sentence "Done — the Christmas tree."
    await delta('World! ', 8)
    await delta('Done — the Christmas tree.', 15)
    await flush()

    expect(replies()).toEqual(['Result.\n\nWorld! Done — the Christmas tree.'])
  })

  it('keeps the next sentence intact even when the preceding chunk was lost and storedTail.end overshot by 1–2 chars', async () => {
    const { delta, flush, reconnect, replies, send, stream } = harness()
    const storedPage: ChatMessage[] = [
      page[0],
      {
        id: '17-assistant',
        role: 'assistant',
        rowId: 17,
        parts: [{ type: 'text', text: 'Result.\n\nWorld! ', sourceRowId: 17 }]
      }
    ]

    await send('message.start', { turn_id: TURN })
    await delta('Result.', 0)
    await flush()
    const baseline = stream.state().messages
    await delta('\n', 7)
    await flush()

    reconnect(storedPage, baseline)

    // "World! " at offset 8..15 was lost to the reconnect; next stamped delta
    // lands at offset 15 while storedTail.end was 16 (due to `\n\n` vs `\n`).
    await delta('Morning! One note.', 15)
    await flush()

    expect(replies()).toEqual(['Result.\n\nWorld! Morning! One note.'])
  })

  it('drops a partial chunk past a lost gap inside a whitespace-shifted stored tail without duplicating it', async () => {
    const { delta, flush, reconnect, replies, send, stream } = harness()
    const storedPage: ChatMessage[] = [
      page[0],
      {
        id: '17-assistant',
        role: 'assistant',
        rowId: 17,
        parts: [{ type: 'text', text: 'Result.\n\nWorld! ', sourceRowId: 17 }]
      }
    ]

    await send('message.start', { turn_id: TURN })
    await delta('Result.', 0)
    await flush()
    const baseline = stream.state().messages
    await delta('\n', 7)
    await flush()

    reconnect(storedPage, baseline)

    // "Wor" at offset 8..11 was lost to the reconnect; "ld! " arrives at offset 11
    // against storedTail `{ end: 16, text: "\nWorld! " }`, then the next sentence lands at 15.
    await delta('ld! ', 11)
    await delta('Morning! One note.', 15)
    await flush()

    expect(replies()).toEqual(['Result.\n\nWorld! Morning! One note.'])
  })
})
