import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  backfillOlderTranscriptPage,
  graftRefreshedTailOntoBackfill,
  mergeNewerTranscriptPage,
  mergeOlderTranscriptPage,
  unhideOpeningUserRows
} from '@/app/chat/transcript-backfill'
import { extendRefreshPageToOverlap, joinBoundaryToolResults } from '@/app/chat/transcript-backfill-overlap'
import { boundRetainedTranscript } from '@/app/chat/transcript-retention'
import { selectTranscriptWindow } from '@/app/chat/transcript-window'
import { chatMessagesEquivalent } from '@/app/session/hooks/use-session-actions/message-equivalence'
import { resolveBranchForkIndex } from '@/components/assistant-ui/thread/fork-marker'
import { buildGroups } from '@/components/assistant-ui/thread/list'
import { responseMessageRole } from '@/components/assistant-ui/thread/response-group'
import { transcriptIdentitySignature, TranscriptRowKeys } from '@/components/assistant-ui/thread/row-keys'
import { getOlderSessionMessages, getSessionMessages } from '@/hermes'
import type * as HermesApi from '@/hermes'
import { toRuntimeMessage } from '@/lib/chat-runtime'
import { $transcriptTailBySessionId, recordTranscriptTail } from '@/store/transcript-tail'
import type { SessionMessage } from '@/types/hermes'

import { chatMessageText, toChatMessages } from '.'

vi.mock('@/hermes', async importOriginal => {
  const actual = await importOriginal<typeof HermesApi>()

  return {
    ...actual,
    getOlderSessionMessages: vi.fn(),
    getSessionMessages: vi.fn()
  }
})

afterEach(() => {
  $transcriptTailBySessionId.set({})
  vi.clearAllMocks()
})

const olderPadding: SessionMessage[] = [
  { role: 'user', id: 1, content: 'older 1', timestamp: 1 },
  { role: 'assistant', id: 2, content: 'reply 1', timestamp: 2 },
  { role: 'user', id: 3, content: 'older 2', timestamp: 3 }
]

describe('compaction_boundary hydration', () => {
  it('retains hidden-summary grouping while rendering a standalone boundary without raw summary text', () => {
    const messages = toChatMessages([
      { role: 'user', id: 1, content: 'question' },
      { role: 'assistant', id: 2, content: 'earlier answer' },
      {
        role: 'user',
        id: 3,
        display_kind: 'hidden',
        display_metadata: { compaction_boundary: true },
        content: '[CONTEXT COMPACTION — REFERENCE ONLY] hidden summary'
      },
      { role: 'assistant', id: 4, content: 'continued answer' }
    ])

    expect(messages.find(message => message.compactionBoundary)).toBeDefined()
    expect(messages.at(-1)).toMatchObject({ afterHiddenPrompt: true, afterSummary: true })
    expect(messages.map(chatMessageText).join(' ')).not.toContain('hidden summary')
  })

  it('hydrates a hidden compaction boundary row from object or JSON-string metadata without raw handoff text', () => {
    for (const displayMetadata of [{ compaction_boundary: true }, JSON.stringify({ compaction_boundary: true })]) {
      const messages = toChatMessages([
        { role: 'user', id: 41, content: 'early turn', timestamp: 1 },
        {
          role: 'user',
          content: '[CONTEXT COMPACTION — REFERENCE ONLY] internal summary',
          display_kind: 'hidden',
          display_metadata: displayMetadata,
          row_id: 42,
          timestamp: 2
        },
        { role: 'user', id: 43, content: 'after compaction', timestamp: 3 }
      ])

      expect(messages).toHaveLength(3)
      expect(messages[1]).toMatchObject({
        id: 'history-synthetic-compaction-boundary-row-42',
        role: 'system',
        compactionBoundary: true,
        rowId: 42,
        timestamp: 2
      })
      expect(chatMessageText(messages[1])).toBe('')
      expect(messages.map(chatMessageText).join(' ')).not.toContain('[CONTEXT COMPACTION')
    }
  })

  it('keeps stable renderer and React keys across page positions when durable identity exists', () => {
    const cases: { label: string; expectedId: string; row: SessionMessage }[] = [
      {
        label: 'REST numeric id',
        expectedId: 'history-synthetic-compaction-boundary-row-42',
        row: {
          role: 'user',
          id: 42,
          content: '[CONTEXT COMPACTION — REFERENCE ONLY] summary',
          display_kind: 'hidden',
          display_metadata: { compaction_boundary: true },
          timestamp: 10
        }
      },
      {
        label: 'gateway row_id',
        expectedId: 'history-synthetic-compaction-boundary-row-42',
        row: {
          role: 'user',
          row_id: 42,
          content: '[CONTEXT COMPACTION — REFERENCE ONLY] summary',
          display_kind: 'hidden',
          display_metadata: { compaction_boundary: true },
          timestamp: 10
        }
      },
      {
        label: 'message_uid fallback',
        expectedId: 'history-synthetic-compaction-boundary-uid-uid%3Acompaction-1-c4ff944f',
        row: {
          role: 'user',
          message_uid: 'uid:compaction-1',
          content: '[CONTEXT COMPACTION — REFERENCE ONLY] summary',
          display_kind: 'hidden',
          display_metadata: { compaction_boundary: true },
          timestamp: 10
        }
      }
    ]

    for (const { expectedId, label, row } of cases) {
      const atStart = toChatMessages([row])
      const shifted = toChatMessages([...olderPadding, row])

      expect(atStart[0]?.id, label).toBe(expectedId)
      expect(shifted[3]?.id, label).toBe(expectedId)

      const rowKeys = new TranscriptRowKeys()
      const keysBefore = rowKeys.resolve(transcriptIdentitySignature(atStart.map(toRuntimeMessage)))
      const keysAfter = rowKeys.resolve(transcriptIdentitySignature(shifted.map(toRuntimeMessage)))
      expect(keysAfter[3], `${label} preserves React key after prepend`).toBe(keysBefore[0])
    }

    const legacy: SessionMessage = {
      role: 'user',
      content: '[CONTEXT COMPACTION — REFERENCE ONLY] legacy',
      display_kind: 'hidden',
      display_metadata: { compaction_boundary: true },
      timestamp: 99
    }
    expect(toChatMessages([legacy])[0]?.id).toBe('99-0-compaction-boundary')
    expect(toChatMessages([...olderPadding, legacy])[3]?.id).toBe('99-3-compaction-boundary')
  })

  it('inserts a non-colliding boundary row before a merged carrier and flushes pending tool calls first', () => {
    const toolTurn: SessionMessage[] = [
      {
        role: 'assistant',
        id: 50,
        content: '',
        tool_calls: [{ id: 'tc-1', type: 'function', function: { name: 'read_file', arguments: '{}' } }],
        timestamp: 5
      }
    ]
    const carrier: SessionMessage = {
      role: 'user',
      content: '[CONTEXT COMPACTION — REFERENCE ONLY] internal summary',
      display_content: 'live user prompt after compaction',
      display_metadata: { compaction_boundary: true },
      row_id: 55,
      timestamp: 10
    } as SessionMessage

    const single = toChatMessages([carrier])
    const withToolsAndPadding = toChatMessages([...olderPadding, ...toolTurn, carrier])

    expect(single).toHaveLength(2)
    expect(single[0]).toMatchObject({
      id: 'history-synthetic-compaction-boundary-row-55',
      role: 'system',
      compactionBoundary: true,
      serverRowSpan: 0,
      timestamp: 10
    })
    expect(single[0]).not.toHaveProperty('rowId')
    expect(single[1]).toMatchObject({
      id: 'history-synthetic-user-row-55',
      role: 'user',
      rowId: 55
    })
    expect(chatMessageText(single[1])).toBe('live user prompt after compaction')

    const shiftedBoundary = withToolsAndPadding.findIndex(m => m.compactionBoundary)
    expect(shiftedBoundary).toBe(4)
    expect(withToolsAndPadding[shiftedBoundary - 1]?.role).toBe('assistant')
    expect(withToolsAndPadding[shiftedBoundary]?.id).toBe('history-synthetic-compaction-boundary-row-55')
    expect(withToolsAndPadding[shiftedBoundary + 1]?.id).toBe('history-synthetic-user-row-55')

    const mergedKeys = new TranscriptRowKeys()
    const keysSingle = mergedKeys.resolve(transcriptIdentitySignature(single.map(toRuntimeMessage)))
    const keysShifted = mergedKeys.resolve(transcriptIdentitySignature(withToolsAndPadding.map(toRuntimeMessage)))
    expect(keysShifted[shiftedBoundary]).toBe(keysSingle[0])
    expect(keysShifted[shiftedBoundary + 1]).toBe(keysSingle[1])
  })

  it('disambiguates reused message_uid values without physical row IDs (P17)', () => {
    const first: SessionMessage = {
      role: 'user',
      message_uid: 'shared-uid',
      content: '[CONTEXT COMPACTION — REFERENCE ONLY] summary 1',
      display_kind: 'hidden',
      display_metadata: { compaction_boundary: true },
      timestamp: 10
    }
    const second: SessionMessage = {
      role: 'user',
      message_uid: 'shared-uid',
      content: '[CONTEXT COMPACTION — REFERENCE ONLY] summary 2',
      display_kind: 'hidden',
      display_metadata: { compaction_boundary: true },
      timestamp: 20
    }

    const hydrated = toChatMessages([first, second])
    expect(hydrated).toHaveLength(2)
    expect(hydrated[0]?.id).not.toBe(hydrated[1]?.id)
  })

  it('hydrates tool-result compaction carriers with boundary before owning tool turn and sanitized output (M4)', () => {
    const call: SessionMessage = {
      role: 'assistant',
      id: 60,
      content: '',
      tool_calls: [{ id: 'tc-1', type: 'function', function: { name: 'read_file', arguments: '{}' } }],
      timestamp: 1
    }
    const toolCarrier: SessionMessage = {
      role: 'tool',
      id: 61,
      tool_call_id: 'tc-1',
      tool_name: 'read_file',
      content: '[PRIOR CONTEXT — for reference only] secret\n---\nfile body',
      display_content: 'file body',
      display_metadata: { compaction_boundary: true },
      timestamp: 2
    }

    const pendingPaired = toChatMessages([call, toolCarrier])
    expect(pendingPaired.map(m => (m.compactionBoundary ? 'B' : m.role))).toEqual(['B', 'assistant'])
    expect(pendingPaired[0]?.serverRowSpan).toBe(0)
    expect(JSON.stringify(pendingPaired)).not.toContain('PRIOR CONTEXT')
    expect(JSON.stringify(pendingPaired[1]?.parts)).toContain('file body')

    const callWithText: SessionMessage = {
      ...call,
      content: 'reading file'
    }
    const resultPaired = toChatMessages([callWithText, toolCarrier])
    expect(resultPaired.map(m => (m.compactionBoundary ? 'B' : m.role))).toEqual(['B', 'assistant'])
    expect(resultPaired[0]?.serverRowSpan).toBe(0)
    expect(JSON.stringify(resultPaired)).not.toContain('PRIOR CONTEXT')

    const orphanCarrier = toChatMessages([toolCarrier])
    expect(orphanCarrier.map(m => (m.compactionBoundary ? 'B' : m.role))).toEqual(['B', 'assistant'])
    expect(orphanCarrier[0]?.serverRowSpan).toBe(0)
    expect(JSON.stringify(orphanCarrier)).not.toContain('PRIOR CONTEXT')
  })

  it('never unhides a compaction handoff or non-opening hidden user row during backfill (B1)', async () => {
    const handoff: SessionMessage = {
      role: 'user',
      id: 42,
      content: '[CONTEXT COMPACTION — REFERENCE ONLY] secret summary',
      display_kind: 'hidden',
      display_metadata: { compaction_boundary: true },
      timestamp: 2
    }
    expect(unhideOpeningUserRows([handoff])[0]?.display_kind).toBe('hidden')
    expect(
      unhideOpeningUserRows([{ role: 'assistant', id: 41, content: 'reply', timestamp: 1 }, handoff])[1]?.display_kind
    ).toBe('hidden')

    const greeting: SessionMessage = {
      role: 'user',
      id: 1,
      content: 'opening greeting',
      display_kind: 'hidden',
      timestamp: 1
    }
    const withGreeting = unhideOpeningUserRows([greeting, handoff])
    expect(withGreeting[0]?.display_kind).toBeUndefined()
    expect(withGreeting[1]?.display_kind).toBe('hidden')

    recordTranscriptTail('sid-b1', {
      messages: [{ role: 'user', id: 200, content: 'tail', timestamp: 200 }],
      pagination: { limit: 1, offset: 0, order: 'latest', returned: 1 }
    })
    vi.mocked(getOlderSessionMessages).mockResolvedValue({
      messages: [handoff, { role: 'user', id: 43, content: 'after', timestamp: 3 }],
      pagination: { limit: 2, offset: 1, order: 'latest', returned: 2 },
      session_id: 'sid-b1'
    } as never)
    const applied: ReturnType<typeof toChatMessages>[] = []
    await backfillOlderTranscriptPage({
      storedSessionId: 'sid-b1',
      isCurrent: () => true,
      applyOlderPage: page => {
        applied.push(page)
        return true
      }
    })
    expect(applied[0]?.some(m => m.compactionBoundary)).toBe(true)
    expect(applied[0]?.map(chatMessageText).join(' ')).not.toContain('[CONTEXT COMPACTION')
    expect(getSessionMessages).not.toHaveBeenCalled()
  })

  it('preserves compaction boundaries and serverRowSpan when joining split tool results (M1)', () => {
    const call: SessionMessage = {
      role: 'assistant',
      id: 31,
      content: '',
      tool_calls: [{ id: 'tc-split', type: 'function', function: { name: 'terminal', arguments: '{}' } }],
      timestamp: 1
    }
    const result: SessionMessage = {
      role: 'tool',
      id: 32,
      tool_call_id: 'tc-split',
      tool_name: 'terminal',
      content: 'ok',
      timestamp: 2
    }
    const boundary: SessionMessage = {
      role: 'user',
      id: 42,
      content: '[CONTEXT COMPACTION — REFERENCE ONLY] summary',
      display_kind: 'hidden',
      display_metadata: { compaction_boundary: true },
      timestamp: 3
    }
    const prompt: SessionMessage = { role: 'user', id: 56, content: 'next', timestamp: 4 }

    const joined = joinBoundaryToolResults(toChatMessages([call]), toChatMessages([result, boundary, prompt]))
    expect(joined.existing[0]?.serverRowSpan).toBe(2)
    expect(joined.newerPage.some(m => m.compactionBoundary && m.rowId === 42)).toBe(true)
    expect(joined.newerPage.some(m => m.rowId === 56)).toBe(true)
    const totalSpan = [...joined.existing, ...joined.newerPage].reduce((sum, m) => sum + (m.serverRowSpan ?? 1), 0)
    expect(totalSpan).toBe(4)
  })

  it('does not duplicate a merged carrier boundary across refresh overlap (M2)', async () => {
    const u1: SessionMessage = { role: 'user', id: 1, content: 'u1', timestamp: 1 }
    const a2: SessionMessage = { role: 'assistant', id: 2, content: 'a2', timestamp: 2 }
    const carrier: SessionMessage = {
      role: 'user',
      id: 55,
      content: '[CONTEXT COMPACTION — REFERENCE ONLY] summary',
      display_content: 'u55',
      display_metadata: { compaction_boundary: true },
      timestamp: 3
    }
    const a56: SessionMessage = { role: 'assistant', id: 56, content: 'a56', timestamp: 4 }

    const previous = toChatMessages([u1, a2])
    const refreshed = toChatMessages([carrier, a56])
    const older = toChatMessages([a2, carrier])
    let served = false
    const extended = await extendRefreshPageToOverlap(refreshed, previous, async () => {
      if (served) {
        return null
      }

      served = true

      return older
    })
    const grafted = graftRefreshedTailOntoBackfill(extended, previous)
    const boundaries = grafted.filter(m => m.compactionBoundary)
    expect(boundaries).toHaveLength(1)
    expect(boundaries[0]?.id).toBe('history-synthetic-compaction-boundary-row-55')
    expect(grafted.map(m => m.id)).toEqual([
      'history-synthetic-user-row-1',
      'history-synthetic-assistant-row-2',
      'history-synthetic-compaction-boundary-row-55',
      'history-synthetic-user-row-55',
      'history-synthetic-assistant-row-56'
    ])
  })

  it('keeps merged boundary and carrier paired across windowing and retention cuts (M3)', () => {
    const heavy = 'x'.repeat(160_000)
    const messages = toChatMessages([
      { role: 'user', id: 1, content: 'u1', timestamp: 1 },
      {
        role: 'user',
        id: 55,
        content: '[CONTEXT COMPACTION — REFERENCE ONLY] summary',
        display_content: heavy,
        display_metadata: { compaction_boundary: true },
        timestamp: 2
      },
      // Single-message weight caps at 300, so 4 heavy messages spend TRANSCRIPT_RETAIN_BUDGET (1200) ending on row 55.
      ...Array.from({ length: 3 }, (_, idx) => ({
        role: (idx % 2 === 0 ? 'assistant' : 'user') as 'user' | 'assistant',
        id: 60 + idx,
        content: heavy,
        timestamp: 5 + idx
      })),
      ...Array.from({ length: 30 }, (_, idx) => ({
        role: (idx % 2 === 0 ? 'user' : 'assistant') as 'user' | 'assistant',
        id: 100 + idx,
        content: idx === 0 ? heavy : `msg ${idx}`,
        timestamp: 10 + idx
      }))
    ])

    const windowed = selectTranscriptWindow(messages, 1)
    expect(windowed.messages[0]?.rowId).not.toBe(55)
    const retained = boundRetainedTranscript(messages, 'history-synthetic-user-row-100')
    expect(retained.released).toBe(true)
    if (retained.released) {
      expect(retained.releasedServerRows).toBe(1)
      expect(retained.messages.some(m => m.compactionBoundary)).toBe(true)
      expect(retained.messages.some(m => m.rowId === 55)).toBe(true)
      expect(retained.messages.some(m => m.rowId === 1)).toBe(false)
    }
  })

  it('preserves gateway row_kind=compaction and message sharing row_id=7 across split pages (M5)', () => {
    const rows: SessionMessage[] = [
      { role: 'system', row_kind: 'compaction', content: 'first', row_id: 5, timestamp: 1 },
      { role: 'system', row_kind: 'compaction', content: 'second', row_id: 7, timestamp: 2 },
      { role: 'user', row_kind: 'message', content: 'question 2', row_id: 7, timestamp: 3 },
      { role: 'assistant', row_kind: 'message', content: 'answer 2', row_id: 8, timestamp: 4 }
    ]
    const hydrated = toChatMessages(rows)
    expect(hydrated[1]?.serverRowSpan).toBe(0)
    expect(hydrated[2]?.rowId).toBe(7)

    const olderMerged = mergeOlderTranscriptPage(hydrated.slice(2), hydrated.slice(0, 2))
    expect(olderMerged.filter(m => m.compactionBoundary)).toHaveLength(2)
    expect(olderMerged.some(m => m.role === 'user' && chatMessageText(m) === 'question 2')).toBe(true)

    const newerMerged = mergeNewerTranscriptPage(hydrated.slice(0, 2), hydrated.slice(2))
    expect(newerMerged.filter(m => m.compactionBoundary)).toHaveLength(2)
    expect(newerMerged.some(m => m.role === 'user' && chatMessageText(m) === 'question 2')).toBe(true)

    const grafted = graftRefreshedTailOntoBackfill(hydrated.slice(2), hydrated)
    expect(grafted.filter(m => m.compactionBoundary)).toHaveLength(2)
    expect(grafted.some(m => m.role === 'user' && chatMessageText(m) === 'question 2')).toBe(true)
  })

  it('preserves standalone boundary rowId for forks and groups boundaries independently (m2)', () => {
    const rows: SessionMessage[] = [
      { role: 'user', id: 41, content: 'before', timestamp: 1 },
      {
        role: 'user',
        id: 42,
        content: '[CONTEXT COMPACTION — REFERENCE ONLY] summary',
        display_kind: 'hidden',
        display_metadata: { compaction_boundary: true },
        timestamp: 2
      },
      { role: 'user', id: 43, content: 'after', timestamp: 3 }
    ]
    const runtime = toChatMessages(rows).map(toRuntimeMessage)
    expect((runtime[1]?.metadata?.custom as Record<string, unknown>)?.rowId).toBe(42)

    const sig = runtime.map((m, i) => `${i}:${m.id}:${responseMessageRole(m)}`).join('\n')
    const groups = buildGroups(sig)
    expect(groups.map(g => g.kind)).toEqual(['turn', 'standalone', 'turn'])

    const forkAfter42 = resolveBranchForkIndex(
      groups,
      [1, 2, 3],
      { forkAfterRowId: 42, forkMessageCount: null, startedAt: 0 },
      [41, 42, 43]
    )
    expect(forkAfter42).toBe(2)
  })

  it('retains UID-only boundaries on refresh graft and disambiguates same-timestamp legacy pages (m3)', async () => {
    const olderUid: SessionMessage = {
      role: 'user',
      message_uid: 'uid-old',
      content: '[CONTEXT COMPACTION — REFERENCE ONLY] old',
      display_kind: 'hidden',
      display_metadata: { compaction_boundary: true },
      timestamp: 1
    }
    const sharedUid: SessionMessage = {
      role: 'user',
      message_uid: 'uid-shared',
      content: '[CONTEXT COMPACTION — REFERENCE ONLY] shared',
      display_kind: 'hidden',
      display_metadata: { compaction_boundary: true },
      timestamp: 2
    }
    const previous = toChatMessages([olderUid, sharedUid])
    const refreshed = toChatMessages([sharedUid])
    const extended = await extendRefreshPageToOverlap(refreshed, previous, async () => null)
    const grafted = graftRefreshedTailOntoBackfill(extended, previous)
    expect(grafted).toHaveLength(2)

    const pageA = toChatMessages([
      {
        role: 'user',
        content: '[CONTEXT COMPACTION — REFERENCE ONLY] a',
        display_kind: 'hidden',
        display_metadata: { compaction_boundary: true },
        timestamp: 123
      }
    ])
    const pageB = toChatMessages([
      {
        role: 'user',
        content: '[CONTEXT COMPACTION — REFERENCE ONLY] b',
        display_kind: 'hidden',
        display_metadata: { compaction_boundary: true },
        timestamp: 123
      }
    ])
    const mergedLegacy = mergeOlderTranscriptPage(pageB, pageA)
    expect(mergedLegacy).toHaveLength(2)
    expect(mergedLegacy[0]?.id).not.toBe(mergedLegacy[1]?.id)
  })

  it('supports gateway session.transcript row_kind=compaction rows and produces none for uncompacted sessions', () => {
    const uncompacted = toChatMessages([
      { role: 'user', content: 'hello', timestamp: 1 },
      { role: 'assistant', content: 'hi', timestamp: 2 }
    ])
    expect(uncompacted.some(m => m.compactionBoundary)).toBe(false)

    const withRowKind = toChatMessages([
      { role: 'user', content: 'hello', timestamp: 1 },
      { role: 'system', row_kind: 'compaction', content: 'summary', row_id: 7, timestamp: 2 }
    ])
    expect(withRowKind.filter(m => m.compactionBoundary)).toHaveLength(1)
    expect(withRowKind[1]).toMatchObject({
      id: 'history-synthetic-compaction-boundary-row-7',
      role: 'system',
      compactionBoundary: true,
      rowId: 7
    })
  })

  it('treats compactionBoundary changes as non-equivalent during transcript refresh reconciliation', () => {
    const plain = { id: 'm1', role: 'system' as const, parts: [] }
    const boundaryA = { id: 'm1', role: 'system' as const, parts: [], compactionBoundary: true }
    const boundaryB = { id: 'm1', role: 'system' as const, parts: [], compactionBoundary: true }

    expect(chatMessagesEquivalent(plain, boundaryA)).toBe(false)
    expect(chatMessagesEquivalent(boundaryA, plain)).toBe(false)
    expect(chatMessagesEquivalent(boundaryA, boundaryB)).toBe(true)
  })
})
