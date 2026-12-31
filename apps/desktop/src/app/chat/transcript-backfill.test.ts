import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { type ChatMessage, chatMessageText, toChatMessages } from '@/lib/chat-messages'
import { coalesceToolOnlyAssistants, createToolMergeCache } from '@/lib/chat-runtime'
import { $transcriptTailBySessionId, recordTranscriptTail, transcriptTailState } from '@/store/transcript-tail'

import {
  _resetTranscriptBackfillForTests,
  backfillOlderTranscriptPage,
  graftRefreshedTailOntoBackfill,
  mergeNewerTranscriptPage,
  mergeOlderTranscriptPage,
  transcriptBackfillAvailable,
  unhideOpeningUserRows
} from './transcript-backfill'
import { extendRefreshPageToOverlap } from './transcript-backfill-overlap'

vi.mock('@/hermes', () => ({
  getOlderSessionMessages: vi.fn(),
  getSessionMessages: vi.fn()
}))

const { getOlderSessionMessages, getSessionMessages } = await import('@/hermes')

const chat = (id: string, rowId?: number): ChatMessage => ({
  id,
  role: 'user',
  parts: [{ type: 'text', text: id }],
  ...(rowId !== undefined ? { rowId } : {})
})

const text = (value: string) => ({ type: 'text' as const, text: value })

const toolCall = (toolCallId: string) => ({ type: 'tool-call' as const, toolCallId, toolName: 'terminal' })

const countText = (messages: ChatMessage[], needle: string) =>
  messages.filter(message => chatMessageText(message).includes(needle)).length

// A stored SessionMessage row: distinct timestamps keep toChatMessages ids
// unique and the row id survives as ChatMessage.rowId.
const row = (rowId: number, text: string) => ({
  id: rowId,
  role: 'user' as const,
  content: text,
  timestamp: 1_000 + rowId
})

describe('transcript tail bookkeeping', () => {
  beforeEach(() => {
    $transcriptTailBySessionId.set({})
  })

  it('marks a full page as possibly truncated with the next offset', () => {
    recordTranscriptTail(
      'stored-1',
      {
        messages: Array.from({ length: 120 }, (_, index) => row(index + 500, `m${index}`)),
        pagination: { limit: 120, offset: 0, order: 'latest', returned: 120 }
      },
      'work'
    )

    expect(transcriptTailState('stored-1')).toEqual({ nextOffset: 120, possiblyTruncated: true, profile: 'work' })
    expect(transcriptBackfillAvailable('stored-1')).toBe(true)
  })

  it('marks a short page as complete', () => {
    recordTranscriptTail('stored-1', {
      messages: [row(1, 'only')],
      pagination: { limit: 120, offset: 0, order: 'latest', returned: 1 }
    })

    expect(transcriptBackfillAvailable('stored-1')).toBe(false)
  })

  it('treats a legacy response without pagination metadata as complete', () => {
    recordTranscriptTail('stored-1', {
      messages: Array.from({ length: 700 }, (_, index) => row(index, `m${index}`))
    })

    expect(transcriptBackfillAvailable('stored-1')).toBe(false)
  })

  it('bounds entries and deterministically evicts the oldest scoped identity', () => {
    const page = {
      messages: [row(1, 'tail')],
      pagination: { limit: 120, offset: 0, order: 'latest' as const, returned: 1 }
    }

    const scope = { connectionId: 'source-a', profile: 'backend' }

    for (let index = 0; index < 257; index += 1) {
      recordTranscriptTail(`bounded-${index}`, page, scope)
    }

    expect(Object.keys($transcriptTailBySessionId.get())).toHaveLength(256)
    expect(transcriptTailState('bounded-0', scope)).toBeUndefined()
    expect(transcriptTailState('bounded-1', scope)).toBeDefined()
    expect(transcriptTailState('bounded-256', scope)).toBeDefined()
  })
})

describe('mergeOlderTranscriptPage', () => {
  it('dedupes rows the store already holds by durable row id', () => {
    const existing = [chat('b', 2), chat('c', 3)]
    // Offset drift: the fetched page overlaps one row we already have.
    const older = [chat('a', 1), chat('b-refetched', 2)]

    expect(mergeOlderTranscriptPage(existing, older).map(m => m.rowId)).toEqual([1, 2, 3])
  })

  it('keeps newer rows after an old tail when a drifting offset returns both overlap and subsequent turns', () => {
    // A page initially ending at row 6 was cached. New turns persisted before
    // the older-page request, so its offset now lands across rows 4–8.
    const existing = [
      chat('one', 1),
      chat('two', 2),
      chat('three', 3),
      chat('four', 4),
      chat('five', 5),
      chat('six', 6)
    ]

    const fetched = [
      chat('four-refetched', 4),
      chat('five-refetched', 5),
      chat('six-refetched', 6),
      chat('seven', 7),
      chat('eight', 8)
    ]

    const merged = mergeOlderTranscriptPage(existing, fetched)

    expect(merged.map(message => message.rowId)).toEqual([1, 2, 3, 4, 5, 6, 7, 8])
    expect(merged.slice(0, 6)).toEqual(existing)
    expect(mergeOlderTranscriptPage(merged, fetched)).toBe(merged)
  })

  it('keeps reference identity when every older row is already present', () => {
    const existing = [chat('a', 1), chat('b', 2)]
    const older = [chat('a', 1)]

    expect(mergeOlderTranscriptPage(existing, older)).toBe(existing)
  })

  it('refuses to paint an older page as the whole transcript', () => {
    const existing: ChatMessage[] = []

    expect(mergeOlderTranscriptPage(existing, [chat('a', 1)])).toBe(existing)
  })

  // Hydration folds a turn into one bubble addressed by its FIRST source row,
  // with the final reply (52203) riding inside as a text part. A drifting
  // older-page fetch that overlaps the just-persisted turn must not paint that
  // reply twice, but must not drop rows the store does not hold either.
  const narration = { type: 'text', text: 'earlier tool narration', sourceRowId: 52201 } as const
  const answer = { type: 'text', text: 'the answer', sourceRowId: 52203 } as const

  const toolCall = {
    type: 'tool-call',
    toolCallId: 't1',
    toolName: 'read_file',
    args: {}
  } as unknown as ChatMessage['parts'][number]

  it.each([
    {
      name: 'drops a fold whose every row is already held live',
      live: { parts: [narration, answer], rowId: 52203 },
      foldParts: [narration, answer],
      expected: ['prompt', 'assistant-stream-1']
    },
    {
      name: 'keeps a fold carrying a tool call and unheld narration',
      live: { parts: [answer], rowId: 52203 },
      foldParts: [toolCall, narration, answer],
      expected: ['prompt', '1770000000000-4-assistant', 'assistant-stream-1']
    },
    {
      name: 'keeps a fold whose first row is held only as a part of another bubble',
      live: { parts: [narration], rowId: 52202 },
      foldParts: [narration, answer],
      expected: ['prompt', '1770000000000-4-assistant', 'assistant-stream-1']
    }
  ])('$name (#123801)', ({ live, foldParts, expected }) => {
    const existing: ChatMessage[] = [
      chat('prompt', 52200),
      { id: 'assistant-stream-1', role: 'assistant', ...live, parts: [...live.parts] }
    ]

    const fold: ChatMessage = {
      id: '1770000000000-4-assistant',
      role: 'assistant',
      parts: [...foldParts],
      rowId: 52201
    }

    expect(
      mergeOlderTranscriptPage(existing, [chat('prompt-refetch', 52200), fold]).map(message => message.id)
    ).toEqual(expected)
  })
})

describe('mergeNewerTranscriptPage', () => {
  it('appends newer rows in chronological order and dedupes overlap by durable row id', () => {
    const existing = [chat('a', 1), chat('b', 2)]
    const newer = [chat('b-refetched', 2), chat('c', 3), chat('d', 4)]

    expect(mergeNewerTranscriptPage(existing, newer).map(message => message.rowId)).toEqual([1, 2, 3, 4])
  })

  it('keeps reference identity when every newer row or folded part row is already present', () => {
    const existing: ChatMessage[] = [
      chat('prompt', 10),
      {
        id: 'assistant-fold',
        role: 'assistant',
        rowId: 11,
        parts: [
          { type: 'text', text: 'narration', sourceRowId: 11 },
          { type: 'text', text: 'answer', sourceRowId: 12 }
        ]
      }
    ]

    const duplicateFold: ChatMessage = {
      id: 'assistant-fold-dup',
      role: 'assistant',
      rowId: 11,
      parts: [{ type: 'text', text: 'answer', sourceRowId: 12 }]
    }

    expect(mergeNewerTranscriptPage(existing, [chat('prompt', 10), duplicateFold])).toBe(existing)
    expect(mergeNewerTranscriptPage([], [chat('a', 1)])).toEqual([])
  })

  it('gives a tool result that opens the newer page to the call that closed the held one', () => {
    const call = (id: number, callId: string) => ({
      id,
      role: 'assistant' as const,
      content: id === 11 ? 'Checking.' : '',
      timestamp: id,
      tool_calls: [{ id: callId, function: { name: 'terminal', arguments: `{"command":"run ${callId}"}` } }]
    })

    const result = (id: number, callId: string) => ({
      id,
      role: 'tool' as const,
      tool_call_id: callId,
      tool_name: 'terminal',
      content: `output of ${callId}`,
      timestamp: id
    })

    // The page limit falls between the second call and its result.
    const held = [
      { id: 10, role: 'user' as const, content: 'check', timestamp: 10 },
      call(11, 'tc-1'),
      result(12, 'tc-1')
    ]

    const newer = [
      call(13, 'tc-2'),
      result(14, 'tc-2'),
      { id: 15, role: 'user' as const, content: 'next', timestamp: 15 }
    ]

    const boundary = held.length + 1
    const rows = [...held, ...newer]

    const rendered = (messages: ChatMessage[]) =>
      coalesceToolOnlyAssistants(messages, createToolMergeCache()).flatMap(message =>
        message.parts.flatMap(part =>
          part.type === 'tool-call'
            ? [{ id: part.toolCallId, result: part.result, unpaired: part.unpairedStoredToolResult }]
            : []
        )
      )

    const paged = mergeNewerTranscriptPage(
      toChatMessages(rows.slice(0, boundary)),
      toChatMessages(rows.slice(boundary))
    )

    // Paging across the boundary renders the calls exactly as one page would.
    expect(rendered(paged)).toEqual(rendered(toChatMessages(rows)))
    expect(rendered(paged).map(call => call.result)).toEqual(['output of tc-1', 'output of tc-2'])
  })
})

describe('graftRefreshedTailOntoBackfill', () => {
  it.each([
    ['full', 'original', false],
    ['full', 'newest', true],
    ['partial', 'original', true],
    ['partial', 'newest', false]
  ] as const)('keeps the %s refresh branches with %s selected (#175927)', (page, selected, rebound) => {
    const refreshed = toChatMessages([
      row(1, 'Earlier prompt'),
      { ...row(2, 'Earlier reply'), role: 'assistant' },
      row(5, 'Try this'),
      { ...row(6, 'Regenerated answer'), role: 'assistant' }
    ])
    const [earlier, earlierReply, prompt, freshAnswer] = refreshed
    const localPrompt = rebound ? prompt : { ...chat('live-prompt'), parts: [text('Try this')] }
    const branchGroupId = `branch:${localPrompt.id}`
    const original: ChatMessage = {
      id: 'original-answer',
      role: 'assistant',
      rowId: 4,
      parts: [{ ...toolCall('original-tool'), result: 'done' }, text('Original answer')],
      branchGroupId,
      hidden: selected !== 'original'
    }
    const newest: ChatMessage = {
      id: 'assistant-stream-1',
      role: 'assistant',
      ...(rebound ? { rowId: freshAnswer.rowId } : {}),
      parts: [text('Regenerated answer')],
      pending: false,
      branchGroupId,
      hidden: selected !== 'newest'
    }

    const tail = page === 'full' ? refreshed : refreshed.slice(1)
    const previous = [earlier, earlierReply, localPrompt, original, newest]
    const merged = graftRefreshedTailOntoBackfill(tail, previous)

    expect(merged.map(chatMessageText)).toEqual([
      'Earlier prompt',
      'Earlier reply',
      'Try this',
      'Original answer',
      'Regenerated answer'
    ])
    expect(merged[2].rowId).toBe(prompt.rowId)
    expect(merged[3]).toMatchObject({ id: original.id, branchGroupId, hidden: selected !== 'original' })
    expect(merged[4]).toMatchObject({
      rowId: freshAnswer.rowId,
      timestamp: freshAnswer.timestamp,
      parts: freshAnswer.parts,
      branchGroupId
    })
    expect(merged[4].hidden === true).toBe(selected !== 'newest')
    expect(graftRefreshedTailOntoBackfill(tail, merged)).toEqual(merged)
  })

  it('does not turn folded interim narration into a third answer (#175927)', () => {
    const prompt = chat('question', 1)
    const branchGroupId = 'branch:question'
    const previous: ChatMessage[] = [
      prompt,
      { id: 'old', role: 'assistant', parts: [text('Old')], branchGroupId, hidden: true },
      { id: 'intro', role: 'assistant', parts: [text('Checking')], branchGroupId, interim: true },
      { id: 'new', role: 'assistant', parts: [text('Done')], branchGroupId, rowId: 4 }
    ]
    const folded: ChatMessage = {
      id: 'stored',
      role: 'assistant',
      rowId: 2,
      parts: [text('Checking'), toolCall('one'), { ...text('Done'), sourceRowId: 4 }]
    }

    const merged = graftRefreshedTailOntoBackfill([prompt, folded], previous)

    expect(merged.map(row => row.id)).toEqual(['question', 'old', 'stored'])
    expect(merged[2]).toMatchObject({ branchGroupId, parts: folded.parts })
  })

  it('shows the newest answer when the narration the reader had open folds into it (#175927)', () => {
    const prompt = chat('question', 1)
    const branchGroupId = 'branch:question'
    const previous: ChatMessage[] = [
      prompt,
      { id: 'old', role: 'assistant', parts: [text('Old')], branchGroupId, hidden: true },
      { id: 'intro', role: 'assistant', parts: [text('Checking')], branchGroupId, interim: true, hidden: false },
      { id: 'new', role: 'assistant', parts: [text('Done')], branchGroupId, hidden: true, rowId: 4 }
    ]
    const folded: ChatMessage = {
      id: 'stored',
      role: 'assistant',
      rowId: 2,
      parts: [text('Checking'), toolCall('one'), { ...text('Done'), sourceRowId: 4 }]
    }

    const merged = graftRefreshedTailOntoBackfill([prompt, folded], previous)

    expect(merged.filter(row => row.role === 'assistant' && !row.hidden).map(row => row.id)).toEqual(['stored'])
  })

  it('does not graft alternatives onto another tool run or a replacement answer (#175927)', () => {
    const prompt = chat('question', 1)
    const branchGroupId = 'branch:question'
    const previous: ChatMessage[] = [
      prompt,
      { id: 'old', role: 'assistant', parts: [text('Old')], branchGroupId, hidden: true },
      { id: 'new', role: 'assistant', parts: [text('Checking'), toolCall('one'), text('Done')], branchGroupId }
    ]

    for (const parts of [
      [text('Checking'), toolCall('two')],
      [text('Checking'), toolCall('one'), text('Changed')]
    ]) {
      const page: ChatMessage[] = [prompt, { id: 'stored', role: 'assistant', rowId: 3, parts }]
      expect(graftRefreshedTailOntoBackfill(page, previous)).toEqual(page)
    }
  })

  it('does not restore a stored answer after a rewind to its prompt (#175927)', () => {
    const prompt = chat('question', 1)
    const branchGroupId = 'branch:question'
    const previous: ChatMessage[] = [
      prompt,
      { id: 'old', role: 'assistant', parts: [text('Old')], branchGroupId, hidden: true },
      { id: 'new', role: 'assistant', parts: [text('New')], branchGroupId, rowId: 3 }
    ]

    expect(graftRefreshedTailOntoBackfill([prompt], previous)).toEqual([prompt])
  })

  it('keeps a live first-turn alternative unless the submission changed (#175927)', () => {
    const refreshed = toChatMessages([row(5, 'Retry'), { ...row(6, 'Done'), role: 'assistant' }])
    const branchGroupId = 'branch:live'
    const previous: ChatMessage[] = [
      { ...chat('live'), parts: [text('Retry')], submissionId: 'one' },
      { id: 'old', role: 'assistant', parts: [text('Old')], branchGroupId, hidden: true },
      { id: 'assistant-stream-1', role: 'assistant', parts: [text('Done')], branchGroupId }
    ]

    expect(graftRefreshedTailOntoBackfill(refreshed, previous).map(chatMessageText)).toEqual(['Retry', 'Old', 'Done'])
    const replacement = [{ ...refreshed[0], submissionId: 'two' }, refreshed[1]]
    expect(graftRefreshedTailOntoBackfill(replacement, previous)).toEqual(replacement)
    expect(graftRefreshedTailOntoBackfill([replacement[0]], previous)).toEqual([replacement[0]])
  })

  it.each([
    ['a rewind to an earlier turn', false],
    ['a different prompt with the same answer', true]
  ] as const)('does not restore answer alternatives after %s (#175927)', (_label, differentPrompt) => {
    const earlier = toChatMessages([row(1, 'Earlier prompt'), { ...row(2, 'Same answer'), role: 'assistant' }])
    const localPrompt = { ...chat('live-prompt'), parts: [text('Regenerated prompt')] }
    const branchGroupId = `branch:${localPrompt.id}`
    const previous: ChatMessage[] = [
      ...earlier,
      localPrompt,
      {
        id: 'original-answer',
        role: 'assistant',
        rowId: 4,
        parts: [text('Original answer')],
        branchGroupId,
        hidden: true
      },
      { id: 'assistant-stream-1', role: 'assistant', parts: [text('Same answer')], branchGroupId }
    ]
    const refreshed = differentPrompt
      ? [...earlier, ...toChatMessages([row(5, 'Replacement prompt'), { ...row(6, 'Same answer'), role: 'assistant' }])]
      : earlier

    expect(graftRefreshedTailOntoBackfill(refreshed, previous)).toEqual(refreshed)
  })

  it('keeps the backfilled prefix when the refreshed tail anchors inside it', () => {
    const previous = [chat('a', 1), chat('b', 2), chat('c', 3)]
    const refreshed = [chat('b', 2), chat('c', 3), chat('d', 4)]

    expect(graftRefreshedTailOntoBackfill(refreshed, previous).map(m => m.rowId)).toEqual([1, 2, 3, 4])
  })

  it('returns the refreshed tail unchanged when no anchor is found', () => {
    const previous = [chat('x', 90), chat('y', 91), chat('z', 92)]
    const refreshed = [chat('p', 200), chat('q', 201)]

    expect(graftRefreshedTailOntoBackfill(refreshed, previous)).toBe(refreshed)
  })

  it('moves an older row that was glued on after the tail back to stored order', () => {
    const previous = [chat('tail-a', 700), chat('tail-b', 701), chat('tail-c', 746), chat('kcsie', 662)]
    const refreshed = [chat('kcsie', 662), chat('tail-a', 700), chat('tail-b', 701), chat('tail-c', 746)]

    expect(graftRefreshedTailOntoBackfill(refreshed, previous).map(message => message.rowId)).toEqual([
      662, 700, 701, 746
    ])

    // A page that starts mid-turn opens with a tool fold that has no stored
    // id. It stays in front of the stored row it preceded.
    const behindEarlier = [chat('earlier', 500), ...previous]
    const withFold = [chat('fold-tools'), ...refreshed, chat('next', 747)]

    expect(graftRefreshedTailOntoBackfill(withFold, behindEarlier).map(message => message.id)).toEqual([
      'earlier',
      'fold-tools',
      'kcsie',
      'tail-a',
      'tail-b',
      'tail-c',
      'next'
    ])
  })

  it('keeps the fresh page copy when the same stored id is on both sides', () => {
    const previous = [chat('tail-a', 700), chat('stale-b', 701), chat('tail-c', 746)]
    const refreshed = [chat('kcsie', 662), chat('fresh-b', 701), chat('tail-c', 746)]

    const merged = graftRefreshedTailOntoBackfill(refreshed, previous)

    expect(merged.map(message => message.rowId)).toEqual([662, 700, 701, 746])
    expect(merged.find(message => message.rowId === 701)).toBe(refreshed[1])
  })

  it('keeps the earlier transcript when a page-local fold precedes a shared durable row', () => {
    const previous = [chat('earlier', 1), chat('prompt', 2), chat('reply', 3)]
    const refreshed = [chat('page-local-fold'), chat('reply-refetched', 3), chat('new-reply', 4)]

    expect(graftRefreshedTailOntoBackfill(refreshed, previous).map(m => m.rowId)).toEqual([1, 2, undefined, 3, 4])
  })

  it('does not treat a page that opens on its own orphan tool fold as behind itself (#124311)', () => {
    const page = [chat('orphan-tools'), chat('user', 122886), chat('assistant', 122887)]

    expect(graftRefreshedTailOntoBackfill(page, page)).toBe(page)
  })

  it('returns the refreshed tail when it is not shorter than the previous transcript', () => {
    const previous = [chat('a', 1)]
    const refreshed = [chat('a', 1), chat('b', 2)]

    expect(graftRefreshedTailOntoBackfill(refreshed, previous)).toBe(refreshed)
  })

  it.each([
    // The page covers the durable window, so the graft takes the page as is.
    [
      'the page replaces the window',
      [chat('tail-a', 700), chat('tail-b', 701), chat('tail-c', 746), chat('kcsie', 662)],
      [chat('kcsie', 662), chat('tail-a', 700), chat('tail-b', 701)],
      746
    ],
    // A row glued on late (row 10 before row 2) sends the graft down the
    // stored-id merge instead of the replace branch.
    ['the stored-id merge runs', [chat('old-glued', 10), chat('tail-b', 2), chat('tail-c', 3)], [chat('tail-b', 2), chat('tail-c', 3)], 4]
  ])('draws a pure-text streaming copy once when %s (#162028)', (_label, window, pageHead, replyRowId) => {
    // The live bubble carries no tool calls, so only its text matches the
    // newest assistant row the page hydrated under a stored id.
    const previous: ChatMessage[] = [
      ...window,
      { id: 'assistant-stream-1', role: 'assistant', pending: true, parts: [{ type: 'text', text: 'reply' }] }
    ]

    const refreshed: ChatMessage[] = [
      ...pageHead,
      { id: `hydrated-${replyRowId}`, role: 'assistant', rowId: replyRowId, parts: [{ type: 'text', text: 'reply' }] }
    ]

    expect(countText(graftRefreshedTailOntoBackfill(refreshed, previous), 'reply')).toBe(1)
  })

  it.each([
    // The stored fold has the call but not the final answer streamed after it.
    ['a final answer the page has not stored', [text('reading'), toolCall('bg-1'), text('final answer')], 'final answer'],
    // A call with no id cannot be matched to a stored one.
    ['a call with no id', [text('reading'), toolCall('bg-1'), toolCall('')], 'reading']
  ])('keeps a live tool bubble with %s (#162028)', (_label, parts, needle) => {
    const previous: ChatMessage[] = [
      chat('old-glued', 10),
      chat('tail-b', 2),
      chat('tail-c', 3),
      { id: 'assistant-stream-1', role: 'assistant', pending: true, parts }
    ]

    const refreshed: ChatMessage[] = [
      chat('tail-b', 2),
      chat('tail-c', 3),
      { id: 'hydrated-4', role: 'assistant', rowId: 4, parts: [text('reading'), toolCall('bg-1')] }
    ]

    const merged = graftRefreshedTailOntoBackfill(refreshed, previous)

    expect(merged.some(message => message.id === 'assistant-stream-1')).toBe(true)
    expect(countText(merged, needle)).toBe(needle === 'reading' ? 2 : 1)
  })

  it('keeps a standalone interim row when the page reaches back before the window (#162028)', () => {
    // No reconciler restores an `assistant-interim-*` row, so it must not
    // let the page replace the window it is part of.
    const previous: ChatMessage[] = [
      chat('tail-a', 700),
      chat('tail-b', 701),
      { id: 'assistant-interim-9', role: 'assistant', pending: false, interim: true, parts: [text('checking...')] }
    ]

    const refreshed: ChatMessage[] = [chat('older', 699), chat('tail-a', 700), chat('tail-b', 701)]

    expect(countText(graftRefreshedTailOntoBackfill(refreshed, previous), 'checking...')).toBe(1)
  })

  it('keeps a parked clarify row at the tail when the page covers the durable rows (#162028)', () => {
    // A parked server request is an ordinary assistant row with no stored
    // id and no display kind. It is the newest live thing, so it stays at
    // the end of the merged window instead of sliding up the conversation.
    const previous: ChatMessage[] = [
      chat('tail-a', 700),
      chat('tail-b', 701),
      chat('tail-c', 746),
      chat('kcsie', 662),
      {
        id: 'clarify-1',
        role: 'assistant',
        parts: [{ type: 'text', text: 'Which file should I edit?' }]
      }
    ]

    const refreshed: ChatMessage[] = [
      chat('kcsie', 662),
      chat('tail-a', 700),
      chat('tail-b', 701),
      chat('tail-c', 746),
      chat('next', 747)
    ]

    const merged = graftRefreshedTailOntoBackfill(refreshed, previous)

    expect(merged.at(-1)?.id).toBe('clarify-1')
    expect(countText(merged, 'Which file should I edit?')).toBe(1)
  })
})

describe('extendRefreshPageToOverlap', () => {
  it('reads older pages until a long refresh shares a durable row with the rendered transcript', async () => {
    const previous = [chat('earlier', 1), chat('prompt', 2), chat('reply', 3)]
    const readOlderPage = vi.fn().mockResolvedValueOnce([chat('reply-refetched', 3), chat('tool-fold', 4)])

    const extended = await extendRefreshPageToOverlap(
      [chat('new-tool', 5), chat('new-reply', 6)],
      previous,
      readOlderPage
    )

    expect(readOlderPage).toHaveBeenCalledTimes(1)
    expect(graftRefreshedTailOntoBackfill(extended, previous).map(message => message.rowId)).toEqual([1, 2, 3, 4, 5, 6])
  })

  it('continues past empty hydrated hidden-row pages and joins boundary tool results across pages', async () => {
    const previous = [chat('anchor', 1)]
    const olderCall: ChatMessage = {
      id: '2-assistant',
      parts: [{ args: {}, toolCallId: 'call-split', toolName: 'terminal', type: 'tool-call' }],
      role: 'assistant',
      rowId: 2
    }
    const newestResult: ChatMessage = {
      id: '3-tool',
      parts: [
        {
          result: 'ok-output',
          toolCallId: 'call-split',
          toolName: 'terminal',
          type: 'tool-call',
          unpairedStoredToolResult: true
        }
      ],
      role: 'assistant',
      rowId: 3
    }
    const readOlderPage = vi
      .fn<() => Promise<ChatMessage[] | null>>()
      .mockResolvedValueOnce([]) // hidden heartbeat / NO_REPLY page
      .mockResolvedValueOnce([chat('anchor', 1), olderCall])

    const extended = await extendRefreshPageToOverlap([newestResult], previous, readOlderPage)

    expect(readOlderPage).toHaveBeenCalledTimes(2)
    expect(extended.map(m => m.rowId)).toEqual([1, 2])
    expect(extended[1]?.parts).toMatchObject([
      { args: {}, result: 'ok-output', toolCallId: 'call-split', toolName: 'terminal', type: 'tool-call' }
    ])
  })

  // Offset paging measures back from the newest row. When a row lands while
  // paging, the next offset can return a page whose minimum row id repeats the
  // previous page's even though the window advanced; only a page that carries
  // no new row is a true repeat. Stopping on the repeated id dropped reaching
  // pages and the painted tail they would have reconnected.
  it('keeps walking when offset drift overlaps an already-read row and deduplicates in transcript order', async () => {
    const previous = [chat('earlier', 1), chat('prompt', 2)]
    const readOlderPage = vi
      .fn<() => Promise<ChatMessage[] | null>>()
      .mockResolvedValueOnce([chat('drifted-b', 50), chat('drifted-c', 51)])
      .mockResolvedValueOnce([chat('drifted-a', 49), chat('drifted-b', 50)])
      .mockResolvedValueOnce([chat('earlier-again', 1), chat('prompt-again', 2)])

    const extended = await extendRefreshPageToOverlap(
      [chat('new-tool', 100), chat('new-reply', 101)],
      previous,
      readOlderPage
    )

    expect(readOlderPage).toHaveBeenCalledTimes(3)
    // Walking the drift page reached the painted rows instead of stopping at it.
    expect(extended.slice(0, 2).map(message => message.rowId)).toEqual([1, 2])
    // Overlapped rows keep a single copy in supplied transcript order.
    expect(extended.map(message => message.rowId)).toEqual([1, 2, 49, 50, 51, 100, 101])
    expect(new Set(extended.map(message => message.rowId)).size).toBe(extended.length)
    expect(extended.slice(-2).map(message => message.rowId)).toEqual([100, 101])
  })

  it('does not prepend newer suffix rows when concurrent inserts push an offset page forward', async () => {
    const previous = [chat('earlier', 1), chat('prompt', 2)]
    const readOlderPage = vi
      .fn<() => Promise<ChatMessage[] | null>>()
      .mockResolvedValueOnce([chat('mid-a', 50), chat('mid-b', 51)])
      .mockResolvedValueOnce([chat('mid-b', 51), chat('newer-from-drift', 52)])
      .mockResolvedValueOnce([chat('earlier-again', 1), chat('prompt-again', 2)])

    const extended = await extendRefreshPageToOverlap(
      [chat('new-tool', 100), chat('new-reply', 101)],
      previous,
      readOlderPage
    )

    expect(readOlderPage).toHaveBeenCalledTimes(3)
    expect(extended.map(message => message.rowId)).toEqual([1, 2, 50, 51, 100, 101])
  })

  it('stops on a page that repeats every durable row it already read', async () => {
    const previous = [chat('earlier', 1)]
    const repeated = [chat('drifted', 50)]
    const readOlderPage = vi
      .fn<() => Promise<ChatMessage[] | null>>()
      .mockResolvedValueOnce(repeated)
      .mockResolvedValue(repeated)

    const extended = await extendRefreshPageToOverlap(
      [chat('new', 100)],
      previous,
      readOlderPage,
      { maxPages: 20 }
    )

    expect(readOlderPage).toHaveBeenCalledTimes(2)
    expect(extended.map(message => message.rowId)).toEqual([100])
  })
})

describe('backfillOlderTranscriptPage', () => {
  beforeEach(() => {
    $transcriptTailBySessionId.set({})
    _resetTranscriptBackfillForTests()
    vi.mocked(getOlderSessionMessages).mockReset()
    vi.mocked(getSessionMessages).mockReset()
    vi.mocked(getSessionMessages).mockResolvedValue({ messages: [], session_id: 'stored-1' } as never)
  })

  afterEach(() => {
    vi.restoreAllMocks()
  })

  const truncatedTail = (nextOffset = 120) => {
    recordTranscriptTail('stored-1', {
      messages: Array.from({ length: 120 }, (_, index) => row(index + nextOffset, `tail${index}`)),
      pagination: { limit: 120, offset: 0, order: 'latest', returned: 120 }
    })
  }

  it('fetches the recorded next offset and applies the converted page', async () => {
    truncatedTail()
    vi.mocked(getOlderSessionMessages).mockResolvedValue({
      messages: [row(1, 'older-1'), row(2, 'older-2')],
      pagination: { limit: 120, offset: 120, order: 'latest', returned: 2 },
      session_id: 'stored-1'
    } as never)

    const applyOlderPage = vi.fn()

    const applied = await backfillOlderTranscriptPage({
      storedSessionId: 'stored-1',
      isCurrent: () => true,
      applyOlderPage
    })

    expect(applied).toBe(true)
    expect(getOlderSessionMessages).toHaveBeenCalledWith('stored-1', undefined, 120)
    // The exhausted tail also fetches the origin page (see the #96875 tests
    // below), so assert the older page landed as the FIRST apply.
    expect(applyOlderPage.mock.calls[0][0].map((m: ChatMessage) => m.rowId)).toEqual([1, 2])
    // A short older page means the transcript is now fully loaded.
    expect(transcriptBackfillAvailable('stored-1')).toBe(false)
  })

  it('keeps the live tail in order when the fetched offset page includes subsequently persisted rows', async () => {
    recordTranscriptTail('stored-1', {
      messages: [row(4, 'four'), row(5, 'five'), row(6, 'six')],
      pagination: { limit: 3, offset: 0, order: 'latest', returned: 3 }
    })
    // Four rows persisted since hydration. Offset 3 now selects rows 5–7,
    // rather than a page wholly before the cached 4–6 tail.
    vi.mocked(getOlderSessionMessages).mockResolvedValue({
      messages: [row(5, 'five'), row(6, 'six'), row(7, 'seven')],
      pagination: { limit: 3, offset: 3, order: 'latest', returned: 3 },
      session_id: 'stored-1'
    } as never)

    let visible = [chat('four', 4), chat('five', 5), chat('six', 6)]

    const applied = await backfillOlderTranscriptPage({
      storedSessionId: 'stored-1',
      isCurrent: () => true,
      applyOlderPage: page => {
        visible = mergeOlderTranscriptPage(visible, page)
      }
    })

    expect(applied).toBe(true)
    expect(getOlderSessionMessages).toHaveBeenCalledWith('stored-1', undefined, 3)
    expect(visible.map(message => message.rowId)).toEqual([4, 5, 6, 7])
    expect(transcriptTailState('stored-1')?.nextOffset).toBe(6)

    vi.mocked(getOlderSessionMessages).mockResolvedValue({
      messages: [row(2, 'two'), row(3, 'three'), row(4, 'four')],
      pagination: { limit: 3, offset: 6, order: 'latest', returned: 3 },
      session_id: 'stored-1'
    } as never)

    await backfillOlderTranscriptPage({
      storedSessionId: 'stored-1',
      isCurrent: () => true,
      applyOlderPage: page => {
        visible = mergeOlderTranscriptPage(visible, page)
      }
    })

    expect(getOlderSessionMessages).toHaveBeenLastCalledWith('stored-1', undefined, 6)
    expect(visible.map(message => message.rowId)).toEqual([2, 3, 4, 5, 6, 7])
  })

  it('backfills the matching connection when two owners share one session id', async () => {
    const sourceA = { connectionId: 'source-a', profile: 'backend-a' }
    const sourceB = { connectionId: 'source-b', profile: 'backend-b' }

    const page = {
      messages: Array.from({ length: 120 }, (_, index) => row(index, `tail${index}`)),
      pagination: { limit: 120, offset: 0, order: 'latest' as const, returned: 120 }
    }

    recordTranscriptTail('same-session', page, sourceA)
    recordTranscriptTail('same-session', page, sourceB)
    vi.mocked(getOlderSessionMessages).mockResolvedValue({
      messages: [row(1, 'older')],
      pagination: { limit: 120, offset: 120, order: 'latest', returned: 1 },
      session_id: 'same-session'
    } as never)

    await backfillOlderTranscriptPage({
      storedSessionId: 'same-session',
      profile: sourceB,
      isCurrent: () => true,
      applyOlderPage: vi.fn()
    })

    expect(getOlderSessionMessages).toHaveBeenCalledWith('same-session', sourceB, 120)
    expect(transcriptTailState('same-session', sourceA)).toMatchObject({ possiblyTruncated: true })
    expect(transcriptTailState('same-session', sourceB)).toMatchObject({ possiblyTruncated: false })
    expect(transcriptTailState('same-session')).toBeUndefined()
  })

  it('falls back to the full transcript when a legacy backend returns no pagination metadata', async () => {
    truncatedTail()
    // Legacy backend: ignores limit/offset/order and one-shots everything.
    vi.mocked(getOlderSessionMessages).mockResolvedValue({
      messages: Array.from({ length: 700 }, (_, index) => row(index, `full${index}`)),
      session_id: 'stored-1'
    } as never)

    const applyOlderPage = vi.fn()

    const applied = await backfillOlderTranscriptPage({
      storedSessionId: 'stored-1',
      isCurrent: () => true,
      applyOlderPage
    })

    expect(applied).toBe(true)
    expect(applyOlderPage.mock.calls[0][0]).toHaveLength(700)
    // One-shot full transcript: the REST action retires.
    expect(transcriptBackfillAvailable('stored-1')).toBe(false)
  })

  it('discards a stale response after a session switch', async () => {
    truncatedTail()
    vi.mocked(getOlderSessionMessages).mockResolvedValue({
      messages: [row(1, 'older-1')],
      pagination: { limit: 120, offset: 120, order: 'latest', returned: 1 },
      session_id: 'stored-1'
    } as never)

    const applyOlderPage = vi.fn()

    const applied = await backfillOlderTranscriptPage({
      storedSessionId: 'stored-1',
      // The user switched sessions while the page was in flight.
      isCurrent: () => false,
      applyOlderPage
    })

    expect(applied).toBe(false)
    expect(applyOlderPage).not.toHaveBeenCalled()
    // Bookkeeping untouched: the next visit re-records the tail anyway.
    expect(transcriptTailState('stored-1')).toMatchObject({ nextOffset: 120, possiblyTruncated: true })
  })

  it('discards an older page when the same session tail was replaced during the fetch', async () => {
    truncatedTail()
    let resolvePage!: (value: unknown) => void
    vi.mocked(getOlderSessionMessages).mockReturnValue(
      // SAFETY: this controlled promise resolves with the exact RPC response shape below.
      new Promise(resolve => {
        resolvePage = resolve
      }) as never
    )
    const applyOlderPage = vi.fn()

    const pending = backfillOlderTranscriptPage({
      storedSessionId: 'stored-1',
      isCurrent: () => true,
      applyOlderPage
    })

    // Rewind/revalidation replaced the display tail without changing the route.
    recordTranscriptTail('stored-1', {
      messages: [row(900, 'replacement')],
      pagination: { limit: 120, offset: 0, order: 'latest', returned: 1 }
    })
    resolvePage({
      messages: [row(1, 'stale older row')],
      pagination: { limit: 120, offset: 120, order: 'latest', returned: 1 },
      session_id: 'stored-1'
    })

    expect(await pending).toBe(false)
    expect(applyOlderPage).not.toHaveBeenCalled()
    expect(transcriptTailState('stored-1')).toMatchObject({ nextOffset: 1, possiblyTruncated: false })
  })

  it('shares one in-flight fetch per stored session', async () => {
    truncatedTail()

    let resolvePage: (value: unknown) => void = () => {}

    vi.mocked(getOlderSessionMessages).mockReturnValue(
      // SAFETY: this controlled promise resolves with the exact RPC response shape below.
      new Promise(resolve => {
        resolvePage = resolve
      }) as never
    )

    const first = backfillOlderTranscriptPage({
      storedSessionId: 'stored-1',
      isCurrent: () => true,
      applyOlderPage: vi.fn()
    })

    const second = backfillOlderTranscriptPage({
      storedSessionId: 'stored-1',
      isCurrent: () => true,
      applyOlderPage: vi.fn()
    })

    expect(second).toBe(first)
    expect(getOlderSessionMessages).toHaveBeenCalledTimes(1)

    resolvePage({
      messages: [row(1, 'older-1')],
      pagination: { limit: 120, offset: 120, order: 'latest', returned: 1 },
      session_id: 'stored-1'
    })

    await first
  })

  it('resolves false without fetching when the tail is not truncated', async () => {
    recordTranscriptTail('stored-1', {
      messages: [row(1, 'only')],
      pagination: { limit: 120, offset: 0, order: 'latest', returned: 1 }
    })

    const applied = await backfillOlderTranscriptPage({
      storedSessionId: 'stored-1',
      isCurrent: () => true,
      applyOlderPage: vi.fn()
    })

    expect(applied).toBe(false)
    expect(getOlderSessionMessages).not.toHaveBeenCalled()
  })

  it('survives a fetch failure and leaves the action retryable', async () => {
    truncatedTail()
    vi.mocked(getOlderSessionMessages).mockRejectedValue(new Error('network down'))

    const applied = await backfillOlderTranscriptPage({
      storedSessionId: 'stored-1',
      isCurrent: () => true,
      applyOlderPage: vi.fn()
    })

    expect(applied).toBe(false)
    expect(transcriptBackfillAvailable('stored-1')).toBe(true)
  })

  // #96875: paging can reach the true top while the opening USER turn is still
  // missing — compaction projection stamps the durable opening row
  // display_kind=hidden (hydration drops it) or the last `latest` page begins
  // at the first assistant row. Once the tail bookkeeping reports the session
  // fully loaded, the oldest display rows must be fetched once and the opening
  // user turn prepended so "Show earlier" lands on the greeting.
  it('fetches the oldest page once paging is exhausted and prepends the opening user turn', async () => {
    truncatedTail()
    // The last older page: full paging history ends at the first assistant row.
    vi.mocked(getOlderSessionMessages).mockResolvedValue({
      messages: [{ ...row(10, 'first-assistant'), role: 'assistant' as const }],
      pagination: { limit: 120, offset: 120, order: 'latest', returned: 1 },
      session_id: 'stored-1'
    } as never)
    // The oldest page (order=oldest, offset 0) holds the greeting, hidden.
    vi.mocked(getSessionMessages).mockResolvedValue({
      messages: [
        {
          id: 1,
          role: 'user' as const,
          content: 'opening greeting',
          display_kind: 'hidden',
          timestamp: 1
        },
        { ...row(10, 'first-assistant'), role: 'assistant' as const }
      ],
      pagination: { limit: 20, offset: 0, order: 'oldest', returned: 2 },
      session_id: 'stored-1'
    } as never)

    const applyOlderPage = vi.fn()

    await backfillOlderTranscriptPage({
      storedSessionId: 'stored-1',
      isCurrent: () => true,
      applyOlderPage
    })

    expect(getSessionMessages).toHaveBeenCalledWith('stored-1', undefined, {
      includeCompacted: true,
      limit: 20,
      offset: 0,
      order: 'oldest'
    })
    // First call: the regular older page. Second call: the origin page.
    expect(applyOlderPage).toHaveBeenCalledTimes(2)
    const originPage = applyOlderPage.mock.calls[1][0] as ChatMessage[]
    expect(originPage[0].role).toBe('user')
    expect(originPage[0].parts[0]).toMatchObject({ type: 'text', text: 'opening greeting' })
  })

  it("never paints a plugin's notice that opened the chat", async () => {
    truncatedTail()
    vi.mocked(getOlderSessionMessages).mockResolvedValue({
      messages: [{ ...row(10, 'the build stopped'), role: 'assistant' as const }],
      pagination: { limit: 120, offset: 120, order: 'latest', returned: 1 },
      session_id: 'stored-1'
    } as never)
    vi.mocked(getSessionMessages).mockResolvedValue({
      messages: [
        { ...row(1, 'watcher: look at the build'), display_kind: 'hidden', display_metadata: { plugin_notice: true } },
        { ...row(10, 'the build stopped'), role: 'assistant' as const }
      ],
      pagination: { limit: 20, offset: 0, order: 'oldest', returned: 2 },
      session_id: 'stored-1'
    } as never)

    const applyOlderPage = vi.fn()

    await backfillOlderTranscriptPage({ storedSessionId: 'stored-1', isCurrent: () => true, applyOlderPage })

    const pages = applyOlderPage.mock.calls.map(call => (call[0] as ChatMessage[]).map(chatMessageText))
    expect(pages).toEqual([['the build stopped'], ['the build stopped']])
  })

  it('does not fetch the oldest page while older pages remain', async () => {
    truncatedTail()
    vi.mocked(getOlderSessionMessages).mockResolvedValue({
      messages: Array.from({ length: 120 }, (_, index) => row(index, `older${index}`)),
      pagination: { limit: 120, offset: 120, order: 'latest', returned: 120 },
      session_id: 'stored-1'
    } as never)

    await backfillOlderTranscriptPage({
      storedSessionId: 'stored-1',
      isCurrent: () => true,
      applyOlderPage: vi.fn()
    })

    expect(getSessionMessages).not.toHaveBeenCalled()
  })

  it('keeps the already-applied older page when the origin fetch fails', async () => {
    truncatedTail()
    vi.mocked(getOlderSessionMessages).mockResolvedValue({
      messages: [row(10, 'first-assistant')],
      pagination: { limit: 120, offset: 120, order: 'latest', returned: 1 },
      session_id: 'stored-1'
    } as never)
    vi.mocked(getSessionMessages).mockRejectedValue(new Error('network down'))

    const applyOlderPage = vi.fn()

    const applied = await backfillOlderTranscriptPage({
      storedSessionId: 'stored-1',
      isCurrent: () => true,
      applyOlderPage
    })

    expect(applied).toBe(true)
    expect(applyOlderPage).toHaveBeenCalledTimes(1)
  })
})

describe('unhideOpeningUserRows', () => {
  it('clears hidden on the opening user row so hydration keeps the greeting', () => {
    const messages = unhideOpeningUserRows([
      {
        id: 1,
        role: 'user',
        content: 'hello there',
        display_kind: 'hidden',
        timestamp: 1
      }
    ])

    expect(messages[0].display_kind).toBeUndefined()
    expect(messages[0].display_content).toBe('hello there')
  })

  it('leaves hidden rows after the opening user turn alone', () => {
    const messages = unhideOpeningUserRows([
      row(1, 'greeting'),
      { id: 2, role: 'user', content: 'scaffolding', display_kind: 'hidden', timestamp: 2 }
    ])

    expect(messages[1].display_kind).toBe('hidden')
  })

  it('leaves a hidden opening row without content hidden', () => {
    const messages = unhideOpeningUserRows([{ id: 1, role: 'user', content: '', display_kind: 'hidden', timestamp: 1 }])

    expect(messages[0].display_kind).toBe('hidden')
  })
})
