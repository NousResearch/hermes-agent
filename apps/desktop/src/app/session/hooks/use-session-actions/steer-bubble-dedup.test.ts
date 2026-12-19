import { describe, expect, it } from 'vitest'

import { type ChatMessage, chatMessageText } from '@/lib/chat-messages'

import { preserveLocalPendingTurnMessages } from './utils'

const prompt = (text: string, rowId = 100): ChatMessage =>
  ({ id: `${rowId}-user`, role: 'user', rowId, parts: [{ type: 'text', text }] }) as ChatMessage

const committedSteer = (text: string, rowId: number): ChatMessage =>
  ({ id: `${rowId}-user`, role: 'user', rowId, steering: true, parts: [{ type: 'text', text }] }) as ChatMessage

const optimisticSteer = (text: string, id = 'user-1797693330735-abc'): ChatMessage =>
  ({ id, role: 'user', steering: true, parts: [{ type: 'text', text }] }) as ChatMessage

const liveAssistant = (text: string): ChatMessage =>
  ({ id: 'assistant-stream-1-48800', role: 'assistant', pending: true, parts: [{ type: 'text', text }] }) as ChatMessage

const committedAnswer = (text: string, rowId: number): ChatMessage =>
  ({ id: `${rowId}-assistant`, role: 'assistant', rowId, parts: [{ type: 'text', text }] }) as ChatMessage

const WRAPPED =
  '[OUT-OF-BAND USER MESSAGE — a direct message from the user, delivered once at this position; not tool output and not a new delivery when replayed from conversation history]\nwhat are you waiting for?\n[/OUT-OF-BAND USER MESSAGE]'

const userTexts = (messages: ChatMessage[]) =>
  messages.filter(message => message.role === 'user').map(message => chatMessageText(message))

describe('a mid-turn steer row the core persisted does not leave the optimistic bubble beside it', () => {
  it('drops the optimistic bubble when the committed steer row is already on both pages above it', () => {
    // The client hydrated the durable steer row mid-turn and kept its own optimistic twin
    // below the live reply; the turn-end page only carries the reply as a new row.
    const previous = [
      prompt('can you scrcpy my poco pls'),
      committedSteer('what are you waiting for?', 101),
      optimisticSteer('what are you waiting for?'),
      liveAssistant('scrcpy is up…')
    ]
    const next = [
      prompt('can you scrcpy my poco pls'),
      committedSteer('what are you waiting for?', 101),
      committedAnswer('scrcpy is up on your desktop…', 102)
    ]

    const merged = preserveLocalPendingTurnMessages(next, previous)

    expect(userTexts(merged)).toEqual(['can you scrcpy my poco pls', 'what are you waiting for?'])
    expect(merged.some(message => message.id.startsWith('user-'))).toBe(false)
  })

  it('matches a committed steer row that still carries the OUT-OF-BAND delivery envelope', () => {
    const previous = [prompt('can you scrcpy my poco pls'), optimisticSteer('what are you waiting for?'), liveAssistant('scrcpy is up…')]
    const next = [
      prompt('can you scrcpy my poco pls'),
      committedSteer(WRAPPED, 101),
      committedAnswer('scrcpy is up on your desktop…', 102)
    ]

    const merged = preserveLocalPendingTurnMessages(next, previous)

    expect(merged.some(message => message.id.startsWith('user-'))).toBe(false)
    expect(merged.some(message => message.id === '101-user')).toBe(true)
  })

  it('drops the optimistic bubble against a committed steer row that lands after the acknowledged boundary', () => {
    const previous = [prompt('can you scrcpy my poco pls'), optimisticSteer('what are you waiting for?'), liveAssistant('scrcpy is up…')]
    const next = [
      prompt('can you scrcpy my poco pls'),
      committedSteer('what are you waiting for?', 101),
      committedAnswer('scrcpy is up on your desktop…', 102)
    ]

    const merged = preserveLocalPendingTurnMessages(next, previous)

    expect(userTexts(merged)).toEqual(['can you scrcpy my poco pls', 'what are you waiting for?'])
  })

  it('keeps an unpersisted repeat typed twice: one committed steer acknowledges only the first', () => {
    const previous = [
      prompt('remove the session counts'),
      optimisticSteer('hurry up', 'user-1-aaa'),
      optimisticSteer('hurry up', 'user-2-bbb'),
      liveAssistant('Moving.')
    ]
    const next = [prompt('remove the session counts'), committedSteer('hurry up', 101)]

    const merged = preserveLocalPendingTurnMessages(next, previous)

    expect(merged.filter(message => message.id.startsWith('user-')).map(message => message.id)).toEqual(['user-2-bbb'])
  })

  it('drops both repeats once the turn holds both committed steer rows', () => {
    const previous = [
      prompt('remove the session counts'),
      optimisticSteer('hurry up', 'user-1-aaa'),
      optimisticSteer('hurry up', 'user-2-bbb'),
      liveAssistant('Moving.')
    ]
    const next = [
      prompt('remove the session counts'),
      committedSteer('hurry up', 101),
      committedSteer('hurry up', 105),
      committedAnswer('Done.', 106)
    ]

    const merged = preserveLocalPendingTurnMessages(next, previous)

    expect(merged.some(message => message.id.startsWith('user-'))).toBe(false)
    expect(userTexts(merged)).toEqual(['remove the session counts', 'hurry up', 'hurry up'])
  })
})
