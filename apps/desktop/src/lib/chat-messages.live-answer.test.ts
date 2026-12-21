import { describe, expect, it } from 'vitest'

import { replyHandOff, replySentences, SpokenLedger } from '@/lib/voice-live-reply'

import type { ChatMessage } from './chat-messages'
import { collectUnspokenTurnSpeech, toChatMessages } from './chat-messages'

// What a live voice is handed of a turn (`collectUnspokenTurnSpeech`'s `answerOnly`, live-answer.ts):
// the answer after the last tool call, and of a running turn only sentences its finished answer
// speaks the same way.

describe('collectUnspokenTurnSpeech for a live voice', () => {
  const assistant = (id: string, text: string, extra: Partial<ChatMessage> = {}): ChatMessage => ({
    id,
    role: 'assistant',
    parts: text ? [{ type: 'text', text }] : [],
    ...extra
  })

  const user = (id: string, text: string): ChatMessage => ({
    id,
    role: 'user',
    parts: [{ type: 'text', text }]
  })

  it('a live voice is handed only the answer after the last tool call, never the working notes before it', () => {
    const ask = { content: 'how many open tasks do I have?', role: 'user' as const, timestamp: 1 }
    const tool = { id: 'tc', function: { name: 'todo', arguments: '{}' } }
    const note = 'I will filter the task list for open items first.'
    const answer = 'You have seven open tasks. Two are due today.'
    // The turn as the chat stores it: a working note with the tool call, its result, the answer.
    const stored = toChatMessages([
      ask,
      { content: note, role: 'assistant', timestamp: 2, tool_calls: [tool] },
      { content: 'ok', role: 'tool', timestamp: 3, tool_call_id: 'tc' },
      { content: answer, role: 'assistant', timestamp: 4 }
    ])
    // The same turn live: the note sealed as an interim, then the tool and the streaming answer.
    const live: ChatMessage[] = [
      user('u1', ask.content),
      assistant('a1', note, { interim: true }),
      {
        id: 'a2',
        parts: [
          { args: {}, toolCallId: 'tc', toolName: 'todo', type: 'tool-call' },
          { text: answer, type: 'text' }
        ],
        role: 'assistant'
      } as ChatMessage
    ]

    for (const turn of [stored, live]) {
      expect(collectUnspokenTurnSpeech(turn, null, undefined, { answerOnly: true })?.text).toBe(answer)
      // Chained voice still reads the whole turn.
      expect(collectUnspokenTurnSpeech(turn, null)?.text).toContain(note)
    }

    // While the turn runs nothing is the answer yet: the note streams in before its tool call does.
    const streamingNote = toChatMessages([ask, { content: note, role: 'assistant', timestamp: 2 }])
    expect(
      collectUnspokenTurnSpeech(streamingNote, null, undefined, { answerOnly: true, turnRunning: true })
    ).toBeNull()
    // A turn that ended right after its tool, with no words after it, still answers with what it said.
    const toolLast = toChatMessages([ask, { content: note, role: 'assistant', timestamp: 2, tool_calls: [tool] }])
    expect(collectUnspokenTurnSpeech(toolLast, null, undefined, { answerOnly: true, turnRunning: true })).toBeNull()
    expect(collectUnspokenTurnSpeech(toolLast, null, undefined, { answerOnly: true })?.text).toBe(note)

    // Streaming once it is likely the answer: every tool has returned and two sentences are sealed,
    // cut at the last sealed one (the reply holds that newest sentence back as well).
    const toolPart = { args: {}, toolCallId: 'tc', toolName: 'todo', type: 'tool-call' } as const
    const running = (result: unknown, answerText: string): ChatMessage[] => [
      user('u1', ask.content),
      assistant('a1', note, { interim: true }),
      {
        id: 'a2',
        parts: [
          { ...toolPart, result },
          { text: answerText, type: 'text' }
        ],
        role: 'assistant'
      } as ChatMessage
    ]
    const streaming = { answerOnly: true, turnRunning: true }
    expect(collectUnspokenTurnSpeech(running('ok', `${answer} More`), null, undefined, streaming)?.text).toBe(answer)
    // A finished last sentence is not held here: only the reply's single newest-sentence hold applies.
    expect(collectUnspokenTurnSpeech(running('ok', answer), null, undefined, streaming)?.text).toBe(answer)
    expect(
      collectUnspokenTurnSpeech(running('ok', 'You have seven open tasks. Two'), null, undefined, streaming)
    ).toBeNull()
    expect(collectUnspokenTurnSpeech(running(undefined, `${answer} More`), null, undefined, streaming)).toBeNull()
    const noTool = [user('u1', 'hi'), assistant('a1', 'Hello there. I am well. And')]
    expect(collectUnspokenTurnSpeech(noTool, null, undefined, streaming)?.text).toBe('Hello there. I am well.')

    // Re-read from stored rows, two working notes fold into one bubble: still two sentences apart.
    const folded = toChatMessages([
      ask,
      { content: 'Working on step 1.', role: 'assistant', timestamp: 2, tool_calls: [tool] },
      { content: 'ok', role: 'tool', timestamp: 3, tool_call_id: 'tc' },
      { content: 'Working on step 2.', role: 'assistant', timestamp: 4, tool_calls: [{ ...tool, id: 'tc2' }] },
      { content: 'ok', role: 'tool', timestamp: 5, tool_call_id: 'tc2' }
    ])
    expect(collectUnspokenTurnSpeech(folded, null, undefined, { answerOnly: true })?.text).toBe(
      'Working on step 1.\n\nWorking on step 2.'
    )
    // A bubble the user stopped (Desktop Stop) is no finished answer: the selector says so.
    const stopped = [
      user('u1', 'list'),
      assistant('a1', 'Task one is open. Task two', { interrupted: true, pending: false })
    ]
    expect(collectUnspokenTurnSpeech(stopped, null, undefined, { answerOnly: true })?.stopped).toBe(true)
    // Reasoning streamed inside one sentence does not split it (its stored row is one text part).
    const thought = {
      id: 'a1',
      parts: [
        { text: 'It is', type: 'text' },
        { text: 'checking', type: 'reasoning' },
        { text: ' open.', type: 'text' }
      ],
      role: 'assistant'
    } as ChatMessage
    expect(collectUnspokenTurnSpeech([user('u1', 'open?'), thought], null, undefined, { answerOnly: true })?.text).toBe(
      'It is open.'
    )
  })

  /** What a live voice is handed of `answer` streamed in `chunks`, as the live hook hands it over
   *  (`driveReply`: the running answer's sentences not yet said, then the finished answer's), and
   *  the finished answer's own sentences. */
  const streamedHandOffs = (chunks: readonly string[]) => {
    const ledger = new SpokenLedger()
    const handed: string[] = []
    const hand = (sentences: string[]) => {
      const unsaid = ledger.unsaid(sentences)
      ledger.mark(unsaid)
      handed.push(...unsaid)
    }

    let text = ''

    for (const chunk of chunks) {
      text += chunk
      const running = [user('u1', 'what does the log say?'), assistant('a1', text, { pending: true })]
      const speech = collectUnspokenTurnSpeech(running, null, undefined, { answerOnly: true, turnRunning: true })
      hand(speech ? replyHandOff(speech.text, { final: false, sealed: false }, false) : [])
    }

    const done = collectUnspokenTurnSpeech(
      [user('u1', 'what does the log say?'), assistant('a1', text)],
      null,
      undefined,
      {
        answerOnly: true
      }
    )
    const final = replySentences(done?.text ?? '', { final: true, sealed: true })
    hand(final)

    return { final, handed }
  }

  // Final review on #173912: a running answer cut inside an inline code span handed over
  // "The log says `Access denied." while the finished answer speaks "The log says Access denied.":
  // the start of the answer was said twice (main says it once).
  it('a running answer is never cut inside an inline code span or a link: nothing is said twice', () => {
    const answer = 'The log says `Access denied. Try again. Error 403` on every request. The token expired. Renew it.'
    const words = answer.split(/(?<= )/)
    const { final, handed } = streamedHandOffs(words)

    expect(handed).toEqual(final)
    expect(handed.slice(0, 3)).toEqual(['The log says Access denied.', 'Try again.', 'Error 403 on every request.'])

    const linked = 'See [the guide. It has steps. Read it](https://example.com/a.b) first. Then retry. Done.'
    const link = streamedHandOffs(linked.split(/(?<= )/))
    expect(link.handed).toEqual(link.final)

    // A `[` inside a link's target (a title, a query like `tags[]`) does not reopen the link text.
    for (const target of [
      'See [the guide](https://example.org/help "[PDF] Start here. Follow the steps. More details") for help. Then retry. Done.',
      'See [the news](https://example.org/?tags[]=news. Read it. Now) for help. Then retry. Done.'
    ]) {
      const bracketed = streamedHandOffs(target.split(/(?<= )/))
      expect(bracketed.handed).toEqual(bracketed.final)
    }
  })

  // The rule behind it: whatever the voice is handed before the turn ends is the start of what the
  // finished answer speaks, for any markdown and any chunking of the stream.
  it('a streamed markdown answer is handed over as its finished sentences, in order, each once', () => {
    const answers = [
      'The log says `Access denied. Try again. Error 403` on every request. The token expired. Renew it.',
      'Read [the release notes. They list it](https://example.com/v1.2/notes) first. Then upgrade. It takes a minute.',
      '**Build passed.** The release is ready. *Tests: all green.* Ship it.',
      'Three steps:\n\n- Open the app. Sign in.\n- Run `make check. now` once. Wait.\n- Read [docs. here](https://x.dev/a.b). Done.\n\nThat is all. Bye.',
      'Run this:\n\n```\necho done. ok.\n```\n\nIt prints two words. Then it exits.',
      'Version 1.2 is out. It fixes `a.b. c` and [this. bug](https://e.com). Update now.'
    ]
    // A small seeded generator: the same chunkings on every run.
    let seed = 173912
    const next = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648

    for (const answer of answers) {
      for (let round = 0; round < 40; round += 1) {
        const chunks: string[] = []

        for (let at = 0; at < answer.length;) {
          const size = 1 + Math.floor(next() * 12)
          chunks.push(answer.slice(at, at + size))
          at += size
        }

        const { final, handed } = streamedHandOffs(chunks)
        expect(handed, JSON.stringify(chunks)).toEqual(final)
      }
    }
  })
})
