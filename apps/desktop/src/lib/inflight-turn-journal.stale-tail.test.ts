import { expect, it } from 'vitest'

import type { ChatMessage } from '@/lib/chat-messages'
import { mergeInFlightMessages } from '@/lib/inflight-turn-journal'

function row(role: 'user' | 'assistant', id: string, text: string, rowId?: number): ChatMessage {
  return { id, role, parts: [{ type: 'text', text }], rowId }
}

// The first prompt is missing inside the page, not before its oldest row.
const page: ChatMessage[] = [
  row('user', 'earlier', 'Before', 1),
  row('assistant', 'reply', 'Still working.', 3),
  row('user', 'next', 'And then?', 4),
  { ...row('assistant', 'done', 'Done.', 5), durableComplete: true }
]

function snapshot(promptRowId?: number) {
  return [row('user', 'missing', 'Inspect', promptRowId), row('assistant', 'stream', 'Still working.')]
}

it('retires an idle replay between a missing durable prompt and a later completed turn', () => {
  const result = mergeInFlightMessages(page, snapshot(2), { keepPending: false })
  expect(result.caughtUp).toBe(true)
  expect(result.messages).toBe(page)
})

it('retires a prompt older than all 120 loaded rows even when neither original row remains', () => {
  const latest = Array.from({ length: 120 }, (_, i) => ({
    ...row('assistant', `a${i}`, `later ${i}`, 100 + i),
    durableComplete: i === 119
  }))
  const result = mergeInFlightMessages(latest, snapshot(2), { keepPending: false })
  expect(result.caughtUp).toBe(true)
  expect(result.messages).toBe(latest)
})

it.each([undefined, 6])('preserves an independent repeated reply (prompt row %s)', promptRowId => {
  const result = mergeInFlightMessages(page, snapshot(promptRowId), { keepPending: false })
  expect(result.caughtUp).toBe(false)
  expect(result.messages.at(-1)?.id).toBe('stream')
})

it('does not count one durable gap reply twice for two equal journal replies', () => {
  const tail = [...snapshot(2), row('assistant', 'repeat', 'Still working.')]
  expect(mergeInFlightMessages(page, tail, { keepPending: false }).caughtUp).toBe(false)
})

it('keeps journal replies when the durable gap contains them in reverse order', () => {
  const reversed = [
    page[0],
    row('assistant', 'second', 'Almost done.', 3),
    { ...page[1], rowId: 4 },
    { ...page[2], rowId: 5 },
    { ...page[3], rowId: 6 }
  ]
  const tail = [...snapshot(2), row('assistant', 'progress', 'Almost done.')]
  expect(mergeInFlightMessages(reversed, tail, { keepPending: false }).caughtUp).toBe(false)
})

it('keeps a match outside the gap and a reply with additional progress', () => {
  const earlier = [page[0], { ...page[1], rowId: 2 }, ...page.slice(2)]
  expect(mergeInFlightMessages(earlier, snapshot(3)).caughtUp).toBe(false)
  const tail = snapshot(2)
  tail[1].parts.push({ type: 'text', text: ' More progress.' })
  expect(mergeInFlightMessages(page, tail).caughtUp).toBe(false)
})

it('does not infer supersession for a live turn or an unfinished later turn', () => {
  expect(mergeInFlightMessages(page, snapshot(2), { keepPending: true }).caughtUp).toBe(false)
  expect(mergeInFlightMessages(page.slice(0, -1), snapshot(2)).caughtUp).toBe(false)
})
