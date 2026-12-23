import { describe, expect, it } from 'vitest'

import { assistantTextPart, chatMessageText, collectTurnSpeech, textPart } from '@/lib/chat-messages'
import type { ChatMessage } from '@/lib/chat-messages'

import { speechMessages } from './speech-messages'

function row(
  id: string,
  role: 'user' | 'assistant',
  text: string,
  extra: Partial<ChatMessage> = {}
): ChatMessage {
  return {
    id,
    role,
    parts: [role === 'assistant' ? assistantTextPart(text) : textPart(text)],
    ...extra
  } as ChatMessage
}

const user = (id: string, text: string): ChatMessage => row(id, 'user', text)

const assistant = (id: string, text: string, extra: Partial<ChatMessage> = {}): ChatMessage =>
  row(id, 'assistant', text, extra)

const TURN_ONE_OPENING = 'Turn one opener: the anchor of this reply sits inside turn one.'
const TURN_ONE_TAIL = 'Turn one tail: still turn one, and the LAST bubble of its reply.'
const TURN_TWO_REPLY = 'Turn two reply: this belongs to the LATER user row and must never be spoken under turn one.'

const SPOKEN = 'The second tool is the likely cause — it shares one key, so its runs show in the same console but live outside this log.'
const REWRITTEN_COPY = `${SPOKEN} `

const ROW_TIMESTAMP = 1792150000000

describe('an in-turn assistant anchor must not cross the next user row', () => {
  const messages = (): ChatMessage[] => [
    user('u1', 'go one'),
    assistant('a1', TURN_ONE_OPENING),
    assistant('a2', TURN_ONE_TAIL),
    user('u2', 'go two'),
    assistant('a3', TURN_TWO_REPLY)
  ]

  it('collects the rest of ITS reply, never the neighbour’s', () => {
    // `a1` is in-group: its next row is an assistant, so its group is still open and
    // the FIRST user row after it is where its text must stop.
    const speech = collectTurnSpeech(messages(), 'a1')

    expect(speech).not.toBeNull()
    expect(speech!.text).toBe(TURN_ONE_TAIL)
    expect(speech!.text).not.toContain(TURN_TWO_REPLY)
  })

  it('stops at its own closing user row even with more bubbles behind it', () => {
    const list = [
      user('u1', 'go one'),
      assistant('a1', TURN_ONE_OPENING),
      assistant('a2', TURN_ONE_TAIL),
      assistant('a2b', 'Turn one postscript: still turn one.'),
      user('u2', 'go two'),
      assistant('a3', TURN_TWO_REPLY)
    ]

    const speech = collectTurnSpeech(list, 'a2')

    expect(speech).not.toBeNull()
    expect(speech!.text).toBe('Turn one postscript: still turn one.')
    expect(speech!.text).not.toContain(TURN_TWO_REPLY)
  })

  it('never returns the neighbour’s reply under the turn that opened before it', () => {
    const list = messages()
    const turnOne = collectTurnSpeech(list, 'u1')

    expect(turnOne!.text).toBe(`${TURN_ONE_OPENING}\n\n${TURN_ONE_TAIL}`)

    // In-group anchors of turn one are all read BEFORE its closing user row, so none of
    // them may ever hand back turn two's reply as turn one's speech.
    for (const anchor of ['a1']) {
      expect(collectTurnSpeech(list, anchor)?.text ?? '').not.toContain(TURN_TWO_REPLY)
    }
  })

  it('a pre-turn anchor reads forward — the row right after it OPENS the group', () => {
    expect(collectTurnSpeech(messages(), 'a2')?.text).toBe(TURN_TWO_REPLY)
  })

  it('a user anchor still owns exactly its own group', () => {
    const speech = collectTurnSpeech(messages(), 'u1')

    expect(speech!.text).toBe(`${TURN_ONE_OPENING}\n\n${TURN_ONE_TAIL}`)
  })

  it('mid-turn interims with no user row at all still collect', () => {
    const speech = collectTurnSpeech(
      [assistant('a1', TURN_ONE_OPENING), assistant('a2', TURN_ONE_TAIL)],
      'a1'
    )

    expect(speech!.text).toBe(TURN_ONE_TAIL)
  })
})

describe('a copy of a row the store already wrote is not new text', () => {
  it('the store-write-twice copy stays folded (trim makes a trailing space the same row)', () => {
    const messages = [
      user('u1', 'go one'),
      assistant('a1', SPOKEN, { timestamp: ROW_TIMESTAMP, messageUid: 'uid-copy' }),
      user('u2', 'go two'),
      assistant('a9', REWRITTEN_COPY, { timestamp: ROW_TIMESTAMP, messageUid: 'uid-copy' })
    ]

    const list = speechMessages(messages)

    expect(list.filter(message => message.role === 'assistant')).toHaveLength(1)
    expect(collectTurnSpeech(list, 'u2')).toBeNull()
  })

  it('one owner for that text once the copy is dropped', () => {
    const messages = [
      user('u1', 'go one'),
      assistant('a1', SPOKEN, { timestamp: ROW_TIMESTAMP, messageUid: 'uid-copy' }),
      user('u2', 'go two'),
      assistant('a9', REWRITTEN_COPY, { timestamp: ROW_TIMESTAMP, messageUid: 'uid-copy' })
    ]

    const list = speechMessages(messages)
    const turns = ['u1', 'u2'].map(anchor => collectTurnSpeech(list, anchor)?.text ?? '')
    const owners = turns.filter(text => text.includes('The second tool is the likely cause'))

    expect(owners).toHaveLength(1)
  })

  it('a genuine repeat is written at a different time and still plays', () => {
    const messages = [
      user('u1', 'go one'),
      assistant('a1', SPOKEN, { timestamp: ROW_TIMESTAMP }),
      user('u2', 'go two'),
      assistant('a9', SPOKEN, { timestamp: ROW_TIMESTAMP + 60_000 })
    ]

    const list = speechMessages(messages)

    expect(list.filter(message => message.role === 'assistant')).toHaveLength(2)
    expect(collectTurnSpeech(list, 'u2')?.text).toBe(SPOKEN)
  })

  it('folds two identical bubbles inside one reply', () => {
    const messages = [
      user('u1', 'go one'),
      assistant('a1', SPOKEN, { timestamp: ROW_TIMESTAMP }),
      assistant('a2', SPOKEN, { timestamp: ROW_TIMESTAMP + 1_000 })
    ]

    const list = speechMessages(messages)

    expect(list.filter(message => message.role === 'assistant')).toHaveLength(2)
    expect(collectTurnSpeech(list, 'u1')?.text).toBe(SPOKEN)
  })
})

describe('the collected text is the bubbles joined in order', () => {
  it('joins a turn’s bubbles on a blank line and reports each start', () => {
    const speech = collectTurnSpeech(
      [user('u1', 'go'), assistant('a1', 'First bubble.'), assistant('a2', 'Second bubble.')],
      'u1'
    )

    expect(speech!.text).toBe('First bubble.\n\nSecond bubble.')
    expect(speech!.id).toBe('a1')
  })

  it('reads a trailing-space variant as the same sentence', () => {
    expect(chatMessageText(assistant('a9', REWRITTEN_COPY)).trim()).toBe(SPOKEN)
  })
})
