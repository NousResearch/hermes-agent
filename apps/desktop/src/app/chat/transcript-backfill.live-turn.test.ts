import { describe, expect, it } from 'vitest'

import { graftRefreshedTailOntoBackfill } from '@/app/chat/transcript-backfill'
import { extendRefreshPageToOverlap } from '@/app/chat/transcript-backfill-overlap'
import {
  preserveLocalPendingTurnMessages,
  reconcileDurableHistory
} from '@/app/session/hooks/use-session-actions/utils'
import { type ChatMessage, chatMessageText, toChatMessages } from '@/lib/chat-messages'
import type { SessionMessage } from '@/types/hermes'

/**
 * A running turn stores its prompt and each finished tool round as it goes, before any completion
 * receipt exists. A refresh that lands mid-turn (reopening the chat, a background read) brings
 * those rows while the window still draws the turn live (#145333).
 */

const at = (id: number) => 1_000 + id

const user = (id: number, text: string, submission?: string): SessionMessage =>
  ({
    id,
    role: 'user',
    content: text,
    timestamp: at(id),
    ...(submission ? { display_metadata: { submission_id: submission } } : {})
  }) as SessionMessage

const narration = (id: number, text: string, call: string): SessionMessage =>
  ({
    id,
    role: 'assistant',
    content: text,
    timestamp: at(id),
    tool_calls: [{ id: call, type: 'function', function: { name: 'terminal', arguments: '{"command":"echo"}' } }]
  }) as SessionMessage

const tool = (id: number, call: string): SessionMessage =>
  ({ id, role: 'tool', content: 'ok', tool_call_id: call, tool_name: 'terminal', timestamp: at(id) }) as SessionMessage

const answer = (id: number, text: string): SessionMessage =>
  ({ id, role: 'assistant', content: text, timestamp: at(id) }) as SessionMessage

const olderTurn = (first: number, tag: string): SessionMessage[] => [
  user(first, `${tag} prompt`),
  narration(first + 1, `${tag} look one`, `${tag}-1`),
  tool(first + 2, `${tag}-1`),
  narration(first + 3, `${tag} look two`, `${tag}-2`),
  tool(first + 4, `${tag}-2`),
  answer(first + 5, `${tag} answer`)
]

const PROMPT = 'tidy the release notes'

const liveCall = (toolCallId: string) => ({
  type: 'tool-call' as const,
  toolCallId,
  toolName: 'terminal',
  args: { command: 'echo' } as never,
  argsText: '{"command":"echo"}',
  result: 'ok',
  completedAt: 2_000
})

/** The window as the live stream drew the running turn: the send, then the streaming reply. */
const liveTurn = (): ChatMessage[] => [
  { id: 'user-sub-live', role: 'user', parts: [{ type: 'text', text: PROMPT }], timestamp: at(13), attachmentRefs: [] },
  {
    id: 'assistant-stream-1',
    role: 'assistant',
    pending: true,
    parts: [
      { type: 'text', text: 'reading the notes' },
      liveCall('live-1'),
      { type: 'text', text: 'checking the links' },
      liveCall('live-2')
    ]
  }
]

/** What the store holds of that turn so far: the prompt under its send id and two finished tool rounds. */
const storedTurn = [
  user(13, PROMPT, 'sub-live'),
  narration(14, 'reading the notes', 'live-1'),
  tool(15, 'live-1'),
  narration(16, 'checking the links', 'live-2'),
  tool(17, 'live-2')
]

const history = [...olderTurn(1, 'old-a'), ...olderTurn(7, 'old-b')]

const count = (messages: ChatMessage[], needle: string) =>
  messages.filter(message => chatMessageText(message).includes(needle)).length

/** The same send made mid-turn: its bubble keeps a screen id and carries the send id beside it. */
const sentMidTurn = (window: ChatMessage[]) =>
  window.map((message, index) =>
    message.role === 'user' && message.rowId === undefined && message.id.startsWith('user-')
      ? { ...message, id: `user-1-${index}`, submissionId: message.id.slice('user-'.length) }
      : message
  )

const compositions = {
  // use-background-sync's sessions.changed / post-turn reads.
  'a background refresh': (page: ChatMessage[], window: ChatMessage[]) =>
    preserveLocalPendingTurnMessages(graftRefreshedTailOntoBackfill(page, window), window),
  'a background refresh after a mid-turn send': (page: ChatMessage[], drawn: ChatMessage[]) => {
    const window = sentMidTurn(drawn)

    return preserveLocalPendingTurnMessages(graftRefreshedTailOntoBackfill(page, window), window)
  },
  // The warm reopen of the chat (use-session-actions' session.activate branch).
  'a warm reopen': (page: ChatMessage[], window: ChatMessage[]) =>
    reconcileDurableHistory(graftRefreshedTailOntoBackfill(page, window), window)
}

describe('a refresh that lands while the turn runs', () => {
  describe.each(Object.entries(compositions))('through %s', (_label, refresh) => {
    it.each([
      // Long chat: the newest page starts inside an older turn (stored-id merge).
      ['a page that starts inside an older turn', history.slice(3)],
      // Short chat: the page is the whole conversation (taken as is).
      ['a page that holds the whole chat', history]
    ])('draws the prompt and the reply once after %s', (_page, pageHead) => {
      const window = [...toChatMessages(history), ...liveTurn()]
      const merged = refresh(toChatMessages([...pageHead, ...storedTurn]), window)

      for (const text of [PROMPT, 'reading the notes', 'checking the links']) {
        expect(count(merged, text), text).toBe(1)
      }

      expect(merged.findLastIndex(message => message.role === 'user')).toBeLessThan(
        merged.findIndex(message => chatMessageText(message).includes('reading the notes'))
      )
    })
  })

  it('keeps a live send whose words the page stores under another send', () => {
    // The same words sent earlier and stored; this send has no row on the page yet.
    const earlier = [user(13, PROMPT, 'sub-earlier'), answer(14, 'notes tidied')]
    const window = [...toChatMessages([...history, ...earlier]), ...liveTurn()]
    const merged = graftRefreshedTailOntoBackfill(toChatMessages([...history.slice(3), ...earlier]), window)

    expect(count(merged, PROMPT)).toBe(2)
    expect(merged.at(-2)?.id).toBe('user-sub-live')
    expect(merged.at(-1)?.id).toBe('assistant-stream-1')
  })

  describe.each(Object.entries(compositions))('through %s with trailing live rows', (_label, refresh) => {
    it('keeps the live stream and a queued follow-up when the running send is on the page', () => {
      const window: ChatMessage[] = [
        ...toChatMessages(history),
        {
          id: 'user-sub-live',
          role: 'user',
          parts: [{ type: 'text', text: PROMPT }],
          timestamp: at(13),
          attachmentRefs: []
        },
        {
          id: 'assistant-stream-1',
          role: 'assistant',
          pending: true,
          parts: [{ type: 'text', text: 'working on it...' }]
        },
        {
          id: 'user-sub-next',
          role: 'user',
          parts: [{ type: 'text', text: 'queued follow-up' }],
          timestamp: at(14),
          attachmentRefs: []
        }
      ]

      const page = toChatMessages([...history.slice(3), user(13, PROMPT, 'sub-live')])
      const merged = refresh(page, window)

      expect(count(merged, PROMPT)).toBe(1)
      expect(count(merged, 'working on it...')).toBe(1)
      expect(count(merged, 'queued follow-up')).toBe(1)
      expect(merged.findIndex(m => chatMessageText(m).includes('working on it...'))).toBeLessThan(
        merged.findIndex(m => chatMessageText(m).includes('queued follow-up'))
      )
    })

    it('keeps the live stream when an interim bubble sits between the prompt and stream', () => {
      const window: ChatMessage[] = [
        ...toChatMessages(history),
        {
          id: 'user-sub-live',
          role: 'user',
          parts: [{ type: 'text', text: PROMPT }],
          timestamp: at(13),
          attachmentRefs: []
        },
        {
          id: 'assistant-interim-1',
          role: 'assistant',
          interim: true,
          parts: [{ type: 'text', text: 'reading the notes' }]
        },
        { id: 'assistant-stream-2', role: 'assistant', pending: true, parts: [{ type: 'text', text: 'finalizing...' }] }
      ]

      const page = toChatMessages([
        ...history.slice(3),
        user(13, PROMPT, 'sub-live'),
        narration(14, 'reading the notes', 'live-1'),
        tool(15, 'live-1')
      ])

      const merged = refresh(page, window)

      expect(count(merged, PROMPT)).toBe(1)
      expect(count(merged, 'reading the notes')).toBe(1)
      expect(count(merged, 'finalizing...')).toBe(1)
    })

    it('matches by submissionId when the stored prompt text differs from the optimistic row', () => {
      const window: ChatMessage[] = [
        ...toChatMessages(history),
        {
          id: 'user-sub-skill',
          role: 'user',
          parts: [{ type: 'text', text: '/tidy notes' }],
          timestamp: at(13),
          attachmentRefs: []
        },
        {
          id: 'assistant-stream-1',
          role: 'assistant',
          pending: true,
          parts: [{ type: 'text', text: 'running skill...' }]
        }
      ]

      const page = toChatMessages([...history.slice(3), user(13, 'Expanded skill instructions for notes', 'sub-skill')])
      const merged = refresh(page, window)

      expect(merged.filter(m => m.id === 'user-sub-skill')).toHaveLength(0)
      expect(count(merged, 'Expanded skill instructions for notes')).toBe(1)
      expect(count(merged, 'running skill...')).toBe(1)
    })
  })

  describe.each(Object.entries(compositions))(
    'through %s, a new reply that repeats the last one (#162028)',
    (_label, refresh) => {
      const row = (id: string, rowId: number, role: ChatMessage['role'] = 'user'): ChatMessage => ({
        id,
        role,
        parts: [{ type: 'text', text: id }],
        rowId
      })

      it.each([
        ['a streaming reply', { id: 'assistant-stream-9', pending: true }],
        ['a standalone interim reply', { id: 'assistant-interim-9', pending: false, interim: true }]
      ])('keeps %s that repeats the previous reply word for word', (_shape, live) => {
        // The page already stores the new prompt; only the previous turn's
        // reply reads "Done.". A row glued on late sends the graft down the
        // stored-id merge, where the text match runs.
        const page: ChatMessage[] = [
          row('tail-a', 1),
          row('tail-b', 2),
          row('Done.', 3, 'assistant'),
          row('and the next one?', 4)
        ]

        const window: ChatMessage[] = [
          row('old-glued', 10),
          ...page,
          { ...live, role: 'assistant', parts: [{ type: 'text', text: 'Done.' }] } as ChatMessage
        ]

        expect(count(refresh(page, window), 'Done.')).toBe(2)
      })
    }
  )
})

describe('a reply that ran while its tab was in the background (#172434)', () => {
  // The tab never got that turn's completion, so the reply is still the live
  // bubble: settled by the next send, with no stored row id and no receipt.
  const looked = [user(13, PROMPT), narration(14, 'reading the notes', 'bg-1'), tool(15, 'bg-1')]
  const reply = answer(16, 'notes tidied')
  const stored = toChatMessages([...looked, reply])
  const next = [user(17, 'and the changelog?'), answer(18, 'changelog done')]

  it.each(Object.entries(compositions))(
    'keeps a missed text-only completion in its own turn through %s',
    (_label, refresh) => {
      const first = user(13, PROMPT)
      const [nextPrompt, nextReply] = toChatMessages(next)
      const window: ChatMessage[] = [
        ...toChatMessages([...history, first]),
        {
          id: 'assistant-stream-1',
          role: 'assistant',
          pending: false,
          parts: [{ type: 'text', text: 'notes tidied' }]
        },
        nextPrompt,
        {
          ...nextReply,
          id: 'assistant-stream-2',
          persistedTurn: { row_ids: [17, 18], user_row_id: 17, final_assistant_row_id: 18, complete: true }
        }
      ]
      const page = toChatMessages([...history.slice(3), first, reply, ...next])
      const merged = refresh(page, window)

      expect(count(merged, 'notes tidied')).toBe(1)
      expect(merged.slice(-3).map(message => chatMessageText(message))).toEqual([
        'notes tidied',
        'and the changelog?',
        'changelog done'
      ])
    }
  )

  const staleBubble: ChatMessage = {
    ...stored[1],
    id: 'assistant-stream-1',
    pending: false,
    rowId: undefined,
    parts: stored[1].parts.map(part => ({ ...part, sourceRowId: undefined }))
  }

  it.each([
    ['its stored prompt', stored[0]],
    ['its live prompt', { id: 'user-sub-bg', role: 'user', parts: [{ type: 'text', text: PROMPT }] } as ChatMessage]
  ])('draws that reply once, above the next turn, with %s', (_label, prompt) => {
    const [nextPrompt, nextReply] = toChatMessages(next)
    const page = toChatMessages([...history.slice(3), ...looked, reply, ...next])
    const window = [
      ...toChatMessages(history),
      prompt,
      staleBubble,
      nextPrompt,
      { ...nextReply, id: 'assistant-stream-2' }
    ]

    const once = preserveLocalPendingTurnMessages(graftRefreshedTailOntoBackfill(page, window), window)
    const twice = preserveLocalPendingTurnMessages(graftRefreshedTailOntoBackfill(page, once), once)
    const texts = twice.map(message => chatMessageText(message))

    expect(count(twice, 'notes tidied')).toBe(1)
    expect(texts.findIndex(text => text.includes('notes tidied'))).toBeLessThan(texts.indexOf('and the changelog?'))
    expect(texts.at(-1)).toBe('changelog done')
  })
})

describe.each(Object.entries(compositions))('a truncated tool turn through %s', (_label, refresh) => {
  it('keeps sealed progress before its folded answer as later replies arrive', () => {
    // Compaction reinserted the prompt and early steps under fresh ids. The
    // page starts mid-turn and still displays an archived round (12–13) in
    // sequence, outside the partial receipt. All tool events reached the UI.
    const pageRows = [
      tool(31, 'call-4'),
      narration(12, 'step 5.', 'call-5'),
      tool(13, 'call-5'),
      narration(32, 'step 6.', 'call-6'),
      tool(33, 'call-6'),
      answer(34, 'notes tidied')
    ]
    const sealed: ChatMessage[] = Array.from({ length: 7 }, (_, i) => ({
      id: `assistant-stream-1-${i}`,
      role: 'assistant',
      pending: false,
      interim: true,
      parts: [...(i ? [liveCall(`call-${i - 1}`)] : []), { type: 'text', text: `step ${i}.` }]
    }))
    const live: ChatMessage[] = [
      ...toChatMessages([user(21, PROMPT)]),
      ...sealed,
      {
        id: 'assistant-stream-1-final',
        role: 'assistant',
        pending: false,
        rowId: 34,
        durableComplete: false,
        persistedTurn: { complete: false, user_row_id: 21, row_ids: [21, 31, 32, 33, 34], final_assistant_row_id: 34 },
        parts: [liveCall('call-6'), { type: 'text', text: 'notes tidied', sourceRowId: 34 }]
      }
    ]

    let window = refresh(toChatMessages(pageRows), live)

    expect(count(window, 'step 3.')).toBe(1)
    expect(chatMessageText(window.at(-1)!)).toContain('notes tidied')

    for (const id of [35, 37]) {
      pageRows.push(user(id, 'what changed?'), answer(id + 1, `reply ${id}`))
      window = refresh(toChatMessages(pageRows.slice(-6)), window)
      expect(chatMessageText(window.at(-1)!)).toBe(`reply ${id}`)
    }
  })
})

describe.each(Object.entries(compositions))(
  'a woken turn whose opening row compaction summarized, through %s',
  (_label, refresh) => {
    // The receipt can name only the rows the turn produced after the cut. The live bubble drew every step.
    const live: ChatMessage = {
      id: 'assistant-stream-1',
      role: 'assistant',
      pending: false,
      rowId: 34,
      durableComplete: false,
      persistedTurn: { complete: false, row_ids: [30, 31, 32, 33, 34], final_assistant_row_id: 34 },
      parts: [
        liveCall('call-1'),
        liveCall('call-2'),
        liveCall('call-3'),
        { type: 'text', text: 'notes tidied', sourceRowId: 34 }
      ]
    }

    // A finished turn that is older than the page, with the line its stream sealed before a tool.
    const earlier: ChatMessage[] = [
      {
        id: 'assistant-stream-0',
        role: 'assistant',
        pending: false,
        interim: true,
        parts: [{ type: 'text', text: 'starting' }]
      },
      { ...toChatMessages([answer(20, 'started')])[0], id: 'assistant-stream-0-final' }
    ]

    const steps = [
      narration(30, 'next one', 'call-2'),
      tool(31, 'call-2'),
      narration(32, 'last one', 'call-3'),
      tool(33, 'call-3')
    ]
    const later = [user(35, 'thanks, again?'), answer(36, 'notes tidied')]

    it.each([
      ['before the next prompt', []],
      ['after the next turn settled', toChatMessages(later)]
    ])('draws its reply once and above later turns when first refreshed %s', (_when, tail) => {
      const page = toChatMessages([...steps, answer(34, 'notes tidied'), ...later])
      let window = [...toChatMessages(history), ...earlier, live, ...tail]

      for (let read = 0; read < 2; read += 1) {
        window = refresh(page, window)

        // The later turn answered in the same words, and both replies stay.
        expect(window.slice(-3).map(message => message.role)).toEqual(['assistant', 'user', 'assistant'])
        expect(chatMessageText(window.at(-3)!)).toContain('notes tidied')
        expect(count(window, 'notes tidied')).toBe(2)
      }
    })

    it('keeps every tool call when a settled follow-up is all the newest page shares', async () => {
      const older = toChatMessages([...history, narration(28, 'first one', 'call-1'), tool(29, 'call-1')])
      const page = toChatMessages([...steps, answer(34, 'notes tidied'), ...later])
      const window = [...toChatMessages(history), live, ...toChatMessages(later)]
      const pages = [older]
      const read = await extendRefreshPageToOverlap(page, window, async () => pages.shift() ?? [])
      const shown = refresh(read, window)

      const calls = shown.flatMap(row =>
        row.parts.flatMap(part => (part.type === 'tool-call' ? [part.toolCallId] : []))
      )

      for (const call of ['call-1', 'call-2', 'call-3']) {
        expect(
          calls.filter(id => id === call),
          call
        ).toHaveLength(1)
      }

      expect(count(shown, 'notes tidied')).toBe(2)
    })

    it('keeps the reply while the page does not hold its final row', () => {
      expect(refresh(toChatMessages(steps), [...toChatMessages(history), live]).at(-1)?.id).toBe('assistant-stream-1')
    })
  }
)
