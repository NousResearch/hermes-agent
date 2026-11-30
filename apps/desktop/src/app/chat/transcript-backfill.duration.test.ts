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
})
