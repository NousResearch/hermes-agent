import { describe, expect, it, vi } from 'vitest'

import { type ChatMessage, chatMessageText, textPart, toChatMessages } from '@/lib/chat-messages'
import type { SessionMessage } from '@/types/hermes'

import {
  extendRefreshPageToOverlap,
  graftRefreshedTailOntoBackfill,
  mergeNewerTranscriptPage,
  mergeOlderTranscriptPage,
  sameRoleMessageUidMatch,
  transcriptMessageUids
} from './transcript-backfill'

const at = (id: number) => 1_700_000_000 + id * 10

const userRow = (id: number, text: string, uid?: string): SessionMessage => ({
  id,
  role: 'user',
  content: text,
  timestamp: at(id),
  ...(uid !== undefined ? { message_uid: uid } : {})
})

const assistantRow = (id: number, text: string, uid?: string): SessionMessage => ({
  id,
  role: 'assistant',
  content: text,
  timestamp: at(id),
  ...(uid !== undefined ? { message_uid: uid } : {})
})

const toolCallAssistantRow = (
  id: number,
  callId: string,
  text = '',
  uid?: string,
  toolName = 'terminal'
): SessionMessage => ({
  id,
  role: 'assistant',
  content: text,
  timestamp: at(id),
  tool_calls: [{ id: callId, type: 'function', function: { name: toolName, arguments: '{"command":"ls"}' } }],
  ...(uid !== undefined ? { message_uid: uid } : {})
})

const toolResultRow = (id: number, callId: string, uid?: string, toolName = 'terminal'): SessionMessage => ({
  id,
  role: 'tool',
  tool_call_id: callId,
  tool_name: toolName,
  content: `output-${callId}`,
  timestamp: at(id),
  ...(uid !== undefined ? { message_uid: uid } : {})
})

/** Full 4-row tool turn: user -> assistant(tool_call) -> tool -> assistant(reply). */
const toolTurnRows = (
  baseId: number,
  turn: number,
  { narration = '', includeToolCallRow = true, rowIds }: { narration?: string; includeToolCallRow?: boolean; rowIds?: [number, number, number, number] } = {}
): SessionMessage[] => {
  const [uId, cId, tId, aId] = rowIds ?? [baseId, baseId + 1, baseId + 2, baseId + 3]
  const callId = `call-t${turn}`

  return [
    userRow(uId, `User turn ${turn}`, `uid-u${turn}`),
    ...(includeToolCallRow ? [toolCallAssistantRow(cId, callId, narration, `uid-ac${turn}`)] : []),
    toolResultRow(tId, callId, `uid-tr${turn}`),
    assistantRow(aId, `Assistant reply ${turn}`, `uid-af${turn}`)
  ]
}

const textSequence = (messages: ChatMessage[]): string[] => messages.map(message => chatMessageText(message).trim())

const toolCallCount = (messages: ChatMessage[]): number =>
  messages.reduce((sum, message) => sum + message.parts.filter(part => part.type === 'tool-call').length, 0)

describe('toChatMessages message_uid hydration', () => {
  it('propagates messageUid and sourceMessageUids across plain and folded tool turns', () => {
    const narrated = toChatMessages([
      userRow(1, 'hello', 'uid-u1'),
      toolCallAssistantRow(2, 'c1', 'Inspecting files', 'uid-a2'),
      toolResultRow(3, 'c1', 'uid-t3'),
      assistantRow(4, 'All clean.', 'uid-a4')
    ])

    expect(narrated).toHaveLength(2)
    expect(narrated[0]).toMatchObject({ rowId: 1, messageUid: 'uid-u1', sourceMessageUids: ['uid-u1'] })
    expect(narrated[1]).toMatchObject({
      rowId: 2,
      messageUid: 'uid-a2',
      sourceMessageUids: ['uid-a2', 'uid-t3', 'uid-a4']
    })
    expect(transcriptMessageUids(narrated[1])).toEqual(['uid-a2', 'uid-t3', 'uid-a4'])

    const toolOnlyStart = toChatMessages([
      toolCallAssistantRow(5, 'c2', '', 'uid-a5'),
      toolResultRow(6, 'c2', 'uid-t6'),
      assistantRow(7, 'Second reply.', 'uid-a7')
    ])

    expect(toolOnlyStart).toHaveLength(1)
    expect(toolOnlyStart[0]).toMatchObject({
      rowId: 7,
      messageUid: 'uid-a7',
      sourceMessageUids: ['uid-a5', 'uid-t6', 'uid-a7']
    })
  })

  it('omits messageUid fields when backend rows omit or blank message_uid', () => {
    const hydrated = toChatMessages([
      userRow(1, 'legacy'),
      { ...assistantRow(2, 'legacy reply'), message_uid: null },
      { ...userRow(3, 'blank'), message_uid: '   ' }
    ])

    for (const message of hydrated) {
      expect(message).not.toHaveProperty('messageUid')
      expect(message).not.toHaveProperty('sourceMessageUids')
      expect(transcriptMessageUids(message)).toEqual([])
    }
  })
})

describe('H-C1: manual /compress mergeOlderTranscriptPage(postCompress, preCompress)', () => {
  it('dedupes re-minted carried tail and preserves [U1, A1, SUMMARY, U2\', A2\'] order', () => {
    const preCompress = toChatMessages([
      userRow(1, 'Turn 1 question', 'uid-u1'),
      assistantRow(2, 'Turn 1 answer', 'uid-a1'),
      ...toolTurnRows(3, 2, { narration: 'Checking turn 2' }),
      ...toolTurnRows(7, 3)
    ])

    // Compaction summarizes turns 1..2 into row 36 and re-mints carried turn 3 as 39..42.
    const postCompress = toChatMessages([
      userRow(36, '[Compaction Summary] Turns 1-2 summarized.', 'uid-summary-1'),
      ...toolTurnRows(39, 3)
    ])

    const merged = mergeOlderTranscriptPage(postCompress, preCompress)

    expect(textSequence(merged)).toEqual([
      'Turn 1 question',
      'Turn 1 answer',
      'User turn 2',
      'Checking turn 2Assistant reply 2',
      '[Compaction Summary] Turns 1-2 summarized.',
      'User turn 3',
      'Assistant reply 3'
    ])
    expect(merged.map(m => m.rowId)).toEqual([1, 2, 3, 4, 36, 39, 42])
    expect(toolCallCount(merged)).toBe(2)
  })

  it('dedupes carried tool-only turns when WS /compress omits empty tool-call assistant rows', () => {
    // REST hydration includes the empty tool-call assistant row (uid-ac3);
    // WS _history_to_messages drops empty tool-call assistant rows and emits tool + final reply.
    const preCompressRest = toChatMessages([
      userRow(1, 'Earlier question', 'uid-u1'),
      assistantRow(2, 'Earlier answer', 'uid-a1'),
      ...toolTurnRows(3, 3, { includeToolCallRow: true })
    ])

    const postCompressWs = toChatMessages([
      userRow(36, '[Compaction Summary] Earlier summarized.', 'uid-summary-1'),
      ...toolTurnRows(39, 3, { includeToolCallRow: false })
    ])

    const merged = mergeOlderTranscriptPage(postCompressWs, preCompressRest)

    expect(textSequence(merged)).toEqual([
      'Earlier question',
      'Earlier answer',
      '[Compaction Summary] Earlier summarized.',
      'User turn 3',
      'Assistant reply 3'
    ])
    expect(merged.map(m => m.rowId)).toEqual([1, 2, 36, 39, 42])
  })

  it('keeps summarized middle turns before SUMMARY when protected head rows are re-minted', () => {
    const preCompress = toChatMessages([
      userRow(1, 'Opening prompt', 'uid-u1'),
      assistantRow(2, 'Opening reply', 'uid-a1'),
      userRow(3, 'Middle prompt', 'uid-u2'),
      assistantRow(4, 'Middle reply', 'uid-a2'),
      userRow(5, 'Tail prompt', 'uid-u3'),
      assistantRow(6, 'Tail reply', 'uid-a3')
    ])

    const postCompress = toChatMessages([
      userRow(33, 'Opening prompt', 'uid-u1'),
      assistantRow(34, 'Opening reply', 'uid-a1'),
      userRow(36, '[Compaction Summary] Middle summarized.', 'uid-summary-1'),
      userRow(39, 'Tail prompt', 'uid-u3'),
      assistantRow(40, 'Tail reply', 'uid-a3')
    ])

    const merged = mergeOlderTranscriptPage(postCompress, preCompress)

    expect(textSequence(merged)).toEqual([
      'Opening prompt',
      'Opening reply',
      'Middle prompt',
      'Middle reply',
      '[Compaction Summary] Middle summarized.',
      'Tail prompt',
      'Tail reply'
    ])
    expect(merged.map(m => m.rowId)).toEqual([33, 34, 3, 4, 36, 39, 40])
  })
})

describe('H-C2: graftRefreshedTailOntoBackfill and mergeOverlappingTail with re-minted rowIds', () => {
  // Mirrors S14: protected head U1'(33) + archived 4..9 + SUMMARY(36) + carried tail 39..58.
  const s14Before = (): ChatMessage[] =>
    toChatMessages([
      userRow(1, 'Turn 1', 'uid-u1'),
      assistantRow(2, 'Reply 1', 'uid-a1'),
      userRow(4, 'Turn 2', 'uid-u2'),
      assistantRow(5, 'Reply 2', 'uid-a2'),
      userRow(7, 'Turn 3', 'uid-u3'),
      assistantRow(9, 'Reply 3', 'uid-a3'),
      ...toolTurnRows(13, 4, { narration: 'Working 4' }),
      ...toolTurnRows(17, 5, { narration: 'Working 5' }),
      ...toolTurnRows(21, 6)
    ])

  const s14AfterCompact = (): ChatMessage[] =>
    toChatMessages([
      userRow(33, 'Turn 1', 'uid-u1'),
      assistantRow(34, 'Reply 1', 'uid-a1'),
      userRow(4, 'Turn 2', 'uid-u2'),
      assistantRow(5, 'Reply 2', 'uid-a2'),
      userRow(7, 'Turn 3', 'uid-u3'),
      assistantRow(9, 'Reply 3', 'uid-a3'),
      userRow(36, '[Compaction Summary]', 'uid-summary'),
      ...toolTurnRows(39, 4, { narration: 'Working 4' }),
      ...toolTurnRows(43, 5, { narration: 'Working 5' }),
      ...toolTurnRows(47, 6)
    ])

  it('anchors re-minted U1\'(33) head at index 0 in exact backend display_order without sorting behind U3(9)', () => {
    const before = s14Before()
    const afterCompact = s14AfterCompact()
    const grafted = graftRefreshedTailOntoBackfill(afterCompact, before)

    expect(grafted).toEqual(afterCompact)
    expect(grafted[0].rowId).toBe(33)
    expect(grafted.map(m => m.rowId)).toEqual([33, 34, 4, 5, 7, 9, 36, 39, 40, 43, 44, 47, 50])
    expect(toolCallCount(grafted)).toBe(3)
  })

  it('keeps U1\'(33) at top and zero duplicates when afterTurn9 appends a new live turn', () => {
    const before = s14Before()
    const afterTurn9 = [
      ...s14AfterCompact(),
      ...toChatMessages([userRow(59, 'Turn 9', 'uid-u9'), assistantRow(60, 'Reply 9', 'uid-a9')])
    ]

    const grafted = graftRefreshedTailOntoBackfill(afterTurn9, before)

    expect(grafted).toEqual(afterTurn9)
    expect(grafted[0].rowId).toBe(33)
    expect(grafted.at(-2)?.rowId).toBe(59)
    expect(grafted.at(-1)?.rowId).toBe(60)
    expect(toolCallCount(grafted)).toBe(3)
  })

  it('keeps a genuinely earlier backfilled prefix when firstDurable anchors by messageUid', () => {
    const previous = toChatMessages([
      userRow(1, 'Backfilled 0', 'uid-u0'),
      assistantRow(2, 'Backfilled reply 0', 'uid-a0'),
      userRow(3, 'Anchored turn', 'uid-u1'),
      assistantRow(4, 'Anchored reply', 'uid-a1')
    ])

    const refreshed = toChatMessages([
      userRow(33, 'Anchored turn', 'uid-u1'),
      assistantRow(34, 'Anchored reply', 'uid-a1'),
      userRow(35, 'New turn', 'uid-u2')
    ])

    const grafted = graftRefreshedTailOntoBackfill(refreshed, previous)

    expect(textSequence(grafted)).toEqual([
      'Backfilled 0',
      'Backfilled reply 0',
      'Anchored turn',
      'Anchored reply',
      'New turn'
    ])
    expect(grafted.map(m => m.rowId)).toEqual([1, 2, 33, 34, 35])
  })

  it('replaces re-minted rows in place inside mergeOverlappingTail preserving chronological slot order', () => {
    // firstDurable(rowId=2) is not in previous, previous holds rowId=1 not in refreshedTail,
    // and rowId=20 is shared -> enters mergeOverlappingTail fallback.
    const previous = toChatMessages([
      userRow(1, 'Earlier kept', 'uid-u0'),
      userRow(13, 'Carried user', 'uid-u4'),
      toolCallAssistantRow(14, 'call-4', 'Working 4', 'uid-ac4'),
      toolResultRow(15, 'call-4', 'uid-tr4'),
      assistantRow(16, 'Carried reply', 'uid-af4'),
      userRow(20, 'Shared later turn', 'uid-u5'),
      assistantRow(21, 'Shared later reply', 'uid-a5')
    ])

    const refreshed = toChatMessages([
      userRow(2, 'Inserted earlier row', 'uid-x2'),
      userRow(39, 'Carried user', 'uid-u4'),
      toolCallAssistantRow(40, 'call-4', 'Working 4', 'uid-ac4'),
      toolResultRow(41, 'call-4', 'uid-tr4'),
      assistantRow(42, 'Carried reply', 'uid-af4'),
      userRow(20, 'Shared later turn', 'uid-u5'),
      assistantRow(21, 'Shared later reply', 'uid-a5')
    ])

    const merged = graftRefreshedTailOntoBackfill(refreshed, previous)

    expect(textSequence(merged)).toEqual([
      'Earlier kept',
      'Inserted earlier row',
      'Carried user',
      'Working 4Carried reply',
      'Shared later turn',
      'Shared later reply'
    ])
    // Re-minted copies (39, 40) replaced old slots (13, 14) IN PLACE before row 20.
    expect(merged.map(m => m.rowId)).toEqual([1, 2, 39, 40, 20, 21])
    expect(toolCallCount(merged)).toBe(1)
  })
})

describe('H-C3: Show earlier backfill, mergeNewerTranscriptPage, and overlap extension', () => {
  it('dedupes pre-compaction older rows against re-minted live tail and preserves ref identity on full overlap', () => {
    const existing = toChatMessages([
      ...toolTurnRows(51, 6, { narration: 'Working 6' }),
      ...toolTurnRows(55, 7)
    ])

    const olderPage = toChatMessages([
      ...toolTurnRows(21, 5),
      ...toolTurnRows(25, 6, { narration: 'Working 6' }),
      ...toolTurnRows(29, 7)
    ])

    const merged = mergeOlderTranscriptPage(existing, olderPage)

    expect(textSequence(merged)).toEqual([
      'User turn 5',
      'Assistant reply 5',
      'User turn 6',
      'Working 6Assistant reply 6',
      'User turn 7',
      'Assistant reply 7'
    ])
    expect(merged.map(m => m.rowId)).toEqual([21, 24, 51, 52, 55, 58])

    // Re-merging a wholly covered older page with old rowIds preserves reference identity.
    const fullyCovered = toChatMessages([
      ...toolTurnRows(25, 6, { narration: 'Working 6' }),
      ...toolTurnRows(29, 7)
    ])

    expect(mergeOlderTranscriptPage(existing, fullyCovered)).toBe(existing)
  })

  it('dedupes re-minted rows in mergeNewerTranscriptPage by same-role messageUid', () => {
    const held = toChatMessages([
      userRow(13, 'Turn 4', 'uid-u4'),
      assistantRow(14, 'Reply 4', 'uid-a4')
    ])

    const fetched = toChatMessages([
      userRow(39, 'Turn 4', 'uid-u4'),
      assistantRow(40, 'Reply 4', 'uid-a4'),
      userRow(41, 'Turn 5', 'uid-u5')
    ])

    const merged = mergeNewerTranscriptPage(held, fetched)
    expect(merged.map(m => m.rowId)).toEqual([13, 14, 41])

    // When every newer row is already covered via messageUid, keep reference identity.
    expect(mergeNewerTranscriptPage(held, fetched.slice(0, 2))).toBe(held)
  })

  it('treats a re-minted messageUid page as already overlapping in extendRefreshPageToOverlap', async () => {
    const previous = toChatMessages([userRow(1, 'Turn 1', 'uid-u1'), assistantRow(2, 'Reply 1', 'uid-a1')])
    const refreshed = toChatMessages([userRow(33, 'Turn 1', 'uid-u1'), assistantRow(34, 'Reply 1', 'uid-a1')])
    const readOlderPage = vi.fn(async () => [])

    const result = await extendRefreshPageToOverlap(refreshed, previous, readOlderPage)

    expect(result).toBe(refreshed)
    expect(readOlderPage).not.toHaveBeenCalled()
  })
})

describe('hard invariants: never dedupe on prose, cross-role uid, partial folds, or live rows', () => {
  it('never dedupes identical prose with no messageUid or different messageUids', () => {
    const existingNoUid = toChatMessages([userRow(1, 'Same words'), assistantRow(2, 'Same reply')])
    const olderNoUid = toChatMessages([userRow(10, 'Same words'), assistantRow(11, 'Same reply')])
    expect(mergeOlderTranscriptPage(existingNoUid, olderNoUid)).toHaveLength(4)
    expect(mergeNewerTranscriptPage(existingNoUid, olderNoUid)).toHaveLength(4)

    const existingDiffUid = toChatMessages([userRow(1, 'Same words', 'uid-a'), assistantRow(2, 'Same reply', 'uid-b')])
    const olderDiffUid = toChatMessages([userRow(10, 'Same words', 'uid-c'), assistantRow(11, 'Same reply', 'uid-d')])
    expect(mergeOlderTranscriptPage(existingDiffUid, olderDiffUid)).toHaveLength(4)
    expect(mergeNewerTranscriptPage(existingDiffUid, olderDiffUid)).toHaveLength(4)

    // Also inside mergeOverlappingTail (shared anchor row 20).
    const prev = toChatMessages([
      userRow(1, 'Earlier', 'uid-0'),
      userRow(13, 'Same words', 'uid-a'),
      userRow(20, 'Shared', 'uid-shared')
    ])

    const fresh = toChatMessages([
      userRow(2, 'Inserted', 'uid-x'),
      userRow(39, 'Same words', 'uid-different'),
      userRow(20, 'Shared', 'uid-shared')
    ])

    const merged = graftRefreshedTailOntoBackfill(fresh, prev)
    expect(merged.filter(m => chatMessageText(m) === 'Same words')).toHaveLength(2)
  })

  it('never matches identical messageUid across different roles', () => {
    const userMsg: ChatMessage = { id: 'u', role: 'user', rowId: 1, messageUid: 'uid-shared', parts: [textPart('hi')] }
    const asstMsg: ChatMessage = {
      id: 'a',
      role: 'assistant',
      rowId: 33,
      messageUid: 'uid-shared',
      parts: [textPart('hi')]
    }

    expect(sameRoleMessageUidMatch(userMsg, asstMsg)).toBe(false)
    expect(mergeOlderTranscriptPage([asstMsg], [userMsg])).toHaveLength(2)
    expect(mergeNewerTranscriptPage([userMsg], [asstMsg])).toHaveLength(2)
  })

  it('keeps a cached fold when the refreshed copy covers only part of its visible source uids', () => {
    const earlier: ChatMessage = { id: 'e', rowId: 1, role: 'user', messageUid: 'u0', parts: [textPart('Earlier')] }
    const shared: ChatMessage = { id: 's', rowId: 20, role: 'system', messageUid: 's20', parts: [textPart('Done')] }

    const cachedMultiReply: ChatMessage = {
      id: 'local',
      rowId: 4,
      role: 'assistant',
      messageUid: 'uid-r1',
      sourceMessageUids: ['uid-r1', 'uid-r2'],
      parts: [
        { type: 'text', text: 'First reply', sourceRowId: 4, sourceMessageUid: 'uid-r1' },
        { type: 'text', text: 'Second reply', sourceRowId: 6, sourceMessageUid: 'uid-r2' }
      ]
    }

    const partialFresh: ChatMessage = {
      id: 'fresh',
      rowId: 40,
      role: 'assistant',
      messageUid: 'uid-r1',
      sourceMessageUids: ['uid-r1'],
      parts: [{ type: 'text', text: 'First reply', sourceRowId: 40, sourceMessageUid: 'uid-r1' }]
    }

    expect(sameRoleMessageUidMatch(cachedMultiReply, partialFresh)).toBe(false)
    const merged = graftRefreshedTailOntoBackfill([partialFresh, shared], [earlier, cachedMultiReply, shared])
    expect(merged).toContain(cachedMultiReply)
    expect(merged).toContain(partialFresh)
  })

  it.each([
    { label: 'streaming', pending: true },
    { label: 'interim', interim: true },
    { label: 'error', error: 'Failed locally' },
    { label: 'incomplete persistedTurn', persistedTurn: { row_ids: [4], complete: false } }
  ])('never discards a $label bubble via messageUid', ({ label: _label, ...flags }) => {
    const earlier: ChatMessage = { id: 'e', rowId: 1, role: 'user', messageUid: 'u0', parts: [textPart('Earlier')] }
    const shared: ChatMessage = { id: 's', rowId: 20, role: 'system', messageUid: 's20', parts: [textPart('Done')] }

    const live: ChatMessage = {
      id: 'live',
      rowId: 4,
      role: 'assistant',
      messageUid: 'uid-a4',
      sourceMessageUids: ['uid-a4'],
      parts: [textPart('Same words')],
      ...flags
    }

    const fresh: ChatMessage = {
      id: 'fresh',
      rowId: 40,
      role: 'assistant',
      messageUid: 'uid-a4',
      sourceMessageUids: ['uid-a4'],
      parts: [textPart('Same words')]
    }

    const merged = graftRefreshedTailOntoBackfill([fresh, shared], [earlier, live, shared])
    expect(merged).toContain(live)
    expect(merged).toContain(fresh)
  })
})
