import { describe, expect, it } from 'vitest'

import { graftRefreshedTailOntoBackfill } from '@/app/chat/transcript-backfill'
import { type ChatMessage, toChatMessages } from '@/lib/chat-messages'
import type { SessionMessage } from '@/types/hermes'

/**
 * The turn-duration badge reads `durationS`, which the live turn stamps at
 * completion. The post-turn refresh replays the persisted rows, which carry no
 * duration — so the graft must carry the live value onto the durable copy or
 * the badge vanishes a second after the reply lands.
 */

const at = (id: number) => 1_000 + id

const rows: SessionMessage[] = [
  { id: 1, role: 'user', content: 'hi', timestamp: at(1) } as SessionMessage,
  { id: 2, role: 'assistant', content: 'hello there', timestamp: at(2) } as SessionMessage
]

const chatText = (message: ChatMessage): string =>
  message.parts.flatMap(part => (part.type === 'text' ? [part.text] : [])).join(' ')

const liveWithDuration = (durationS: number): ChatMessage[] => {
  const messages = toChatMessages(rows)

  return messages.map(message =>
    message.role === 'assistant' ? { ...message, durationS } : message
  )
}

describe('graftRefreshedTailOntoBackfill — turn duration', () => {
  it('keeps the live turn duration on the durable copy', () => {
    const refreshed = toChatMessages(rows)
    const grafted = graftRefreshedTailOntoBackfill(refreshed, liveWithDuration(12))

    const assistant = grafted.filter(message => message.role === 'assistant')

    expect(assistant).toHaveLength(1)
    expect(assistant[0].durationS).toBe(12)
  })

  it('does not invent a duration when the live turn never stamped one', () => {
    const refreshed = toChatMessages(rows)
    const grafted = graftRefreshedTailOntoBackfill(refreshed, toChatMessages(rows))

    expect(grafted.filter(message => message.role === 'assistant')[0].durationS).toBeUndefined()
  })

  it('keeps a duration the refreshed page already carries', () => {
    const refreshed = toChatMessages(rows).map(message =>
      message.role === 'assistant' ? { ...message, durationS: 30 } : message
    )

    const grafted = graftRefreshedTailOntoBackfill(refreshed, liveWithDuration(12))

    expect(grafted.filter(message => message.role === 'assistant')[0].durationS).toBe(30)
  })

  it('keeps the live reply when the page is read before its row is durable', () => {
    // The durable insert lands in the same second as the refresh, so the page
    // comes back one row short. The live copy is the only one with a duration.
    const refreshed = toChatMessages(rows.slice(0, 1))
    const grafted = graftRefreshedTailOntoBackfill(refreshed, liveWithDuration(13))

    const assistant = grafted.filter(message => message.role === 'assistant')

    expect(assistant).toHaveLength(1)
    expect(assistant[0].durationS).toBe(13)
  })

  it('carries the duration onto a durable copy that has no row id yet', () => {
    const refreshed = toChatMessages(rows).map(message =>
      message.role === 'assistant' ? { ...message, rowId: undefined } : message
    )

    const grafted = graftRefreshedTailOntoBackfill(refreshed, liveWithDuration(13))
    const assistant = grafted.filter(message => message.role === 'assistant')

    expect(assistant).toHaveLength(1)
    expect(assistant[0].durationS).toBe(13)
  })

  it('keeps an earlier reply wall-clock time across a later turn refresh', () => {
    const twoTurns: SessionMessage[] = [
      ...rows,
      { id: 3, role: 'user', content: 'again', timestamp: at(3) } as SessionMessage,
      { id: 4, role: 'assistant', content: 'second reply', timestamp: at(4) } as SessionMessage
    ]

    const previous = toChatMessages(twoTurns).map(message => {
      if (message.rowId === 2) {
        return { ...message, durationS: 12 }
      }

      return message.rowId === 4 ? { ...message, durationS: 5 } : message
    })

    const grafted = graftRefreshedTailOntoBackfill(toChatMessages(twoTurns), previous)
    const durations = new Map(
      grafted.filter(message => message.role === 'assistant').map(message => [message.rowId, message.durationS])
    )

    expect(durations.get(2)).toBe(12)
    expect(durations.get(4)).toBe(5)
  })

  it('does not resurrect the live reply over a page that already moved on', () => {
    const ahead: SessionMessage[] = [
      ...rows.slice(0, 1),
      { id: 3, role: 'assistant', content: 'a newer reply', timestamp: at(3) } as SessionMessage
    ]

    const grafted = graftRefreshedTailOntoBackfill(toChatMessages(ahead), liveWithDuration(13))

    expect(grafted.map(message => (message.role === 'assistant' ? chatText(message) : ''))).not.toContain(
      'hello there'
    )
  })
})
