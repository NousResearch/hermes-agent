import { describe, expect, it } from 'vitest'

import { graftRefreshedTailOntoBackfill } from '@/app/chat/transcript-backfill'
import { type ChatMessage, type ChatMessagePart, textPart } from '@/lib/chat-messages'

import { mergeToolOnlyTurn, pageReplyCommittingLiveRow } from './committed-reply'
import { optimisticUserMatchesCommitted } from './optimistic-user-dedup'
import {
  overlayConcurrentMessageChanges,
  preserveLocalPendingTurnMessages,
  reconcileDurableHistory,
  reconcileResumeMessages
} from './utils'

const SUB = '11111111-2222-4333-8444-555555555555'
const REPEAT_SUB = 'aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee'

const tool = (toolCallId: string, toolName = 'terminal', result: unknown = 'ok'): ChatMessagePart =>
  ({ type: 'tool-call', toolCallId, toolName, args: {}, argsText: '{}', result }) as ChatMessagePart

const pendingTool = (toolCallId: string, toolName = 'terminal'): ChatMessagePart =>
  ({ type: 'tool-call', toolCallId, toolName, args: {}, argsText: '{}' }) as ChatMessagePart

const msg = (
  id: string,
  role: ChatMessage['role'],
  parts: ChatMessagePart[],
  extra: Partial<ChatMessage> = {}
): ChatMessage => ({ id, role, parts, ...extra }) as ChatMessage

const prevReply = msg('history-row-100', 'assistant', [textPart('prev')], { rowId: 100 })
const storedUser = msg('history-row-101', 'user', [textPart("run the release checks")], {
  rowId: 101,
  submissionId: SUB
})
const optUser = msg(`user-${SUB}`, 'user', [textPart("run the release checks")])
const repeatOptUser = msg(`user-${REPEAT_SUB}`, 'user', [textPart("run the release checks")])

describe('optimistic user submission-id dedupe (HADESK-540)', () => {
  it('overlayConcurrentMessageChanges suppresses an unbound user-<submissionId> already stored on the page', () => {
    const baseline = [prevReply]
    const page = [prevReply, storedUser]
    const current = [prevReply, optUser, repeatOptUser]

    const overlaid = overlayConcurrentMessageChanges(page, baseline, current)

    // Matching submissionId is dropped even without rowId; an intentional repeat
    // with the same text and a fresh submissionId survives.
    expect(overlaid.map(message => message.id)).toEqual([prevReply.id, storedUser.id, repeatOptUser.id])
  })

  it('overlayConcurrentMessageChanges drops a duplicate user-<submissionId> already carried in nextMessages', () => {
    const editedOpt = { ...optUser, parts: [textPart("run the release checks (resolved)")] }
    const overlaid = overlayConcurrentMessageChanges(
      [prevReply, storedUser, optUser],
      [prevReply, optUser],
      [prevReply, editedOpt]
    )

    expect(overlaid.map(message => message.id)).toEqual([prevReply.id, storedUser.id])
  })

  it('overlayConcurrentMessageChanges retires an unchanged duplicate user-<submissionId> in nextMessages when only the assistant advances', () => {
    const streamBefore = msg('assistant-stream-sid', 'assistant', [tool('c1')], { pending: true })
    const streamAfter = msg('assistant-stream-sid', 'assistant', [tool('c1'), tool('c2')], { pending: true })
    const fold = msg('history-row-102', 'assistant', [tool('c1'), tool('c2')], { rowId: 102 })

    const overlaid = overlayConcurrentMessageChanges(
      [prevReply, storedUser, optUser, fold],
      [prevReply, optUser, streamBefore],
      [prevReply, optUser, streamAfter]
    )

    expect(overlaid.map(message => message.id)).toEqual([prevReply.id, storedUser.id, streamAfter.id])
  })

  it('overlayConcurrentMessageChanges matches batched submissionIds on a stored prompt', () => {
    const batched = { ...storedUser, submissionId: 'other-sub', submissionIds: ['other-sub', SUB] }
    const overlaid = overlayConcurrentMessageChanges([prevReply, batched], [prevReply], [prevReply, optUser])

    expect(overlaid.map(message => message.id)).toEqual([prevReply.id, batched.id])
  })

  it('preserveLocalPendingTurnMessages retires an unbound user-<submissionId> placed after the acknowledged boundary', () => {
    const fold2 = msg('history-row-200', 'assistant', [tool('c2')], { rowId: 200 })
    const fold3 = msg('history-row-300', 'assistant', [tool('c3')], { rowId: 300 })
    const stream = msg('assistant-stream-sid', 'assistant', [tool('c2')], { pending: true })

    // Orphan optimistic row sits after fold2 (the acknowledged boundary).
    const previous = [fold2, optUser, stream]
    const fullPage = [prevReply, storedUser, fold2, fold3]
    const grafted = graftRefreshedTailOntoBackfill(fullPage, previous)
    const reconciled = reconcileDurableHistory(grafted, previous)

    expect(reconciled.filter(message => message.role === 'user').map(message => message.id)).toEqual([storedUser.id])
  })

  it('preserveLocalPendingTurnMessages keeps a repeat prompt and rejects conflicting rowId identity', () => {
    const fold2 = msg('history-row-200', 'assistant', [tool('c2')], { rowId: 200 })
    const conflicting = { ...optUser, rowId: 9999999 }

    const withRepeat = preserveLocalPendingTurnMessages([prevReply, storedUser, fold2], [fold2, repeatOptUser])
    expect(withRepeat.map(message => message.id)).toEqual([prevReply.id, storedUser.id, fold2.id, repeatOptUser.id])

    const withConflict = preserveLocalPendingTurnMessages([prevReply, storedUser, fold2], [fold2, conflicting])
    expect(withConflict.map(message => message.id)).toEqual([prevReply.id, storedUser.id, fold2.id, conflicting.id])
  })

  it('keeps an excluded stream visible to truncated-page coverage without re-appending it', () => {
    const fold2 = msg('history-row-200', 'assistant', [tool('c2')], { rowId: 200 })
    const stream = msg('assistant-stream-sid', 'assistant', [tool('c1'), tool('c2'), tool('c3')], { pending: true })

    const merged = preserveLocalPendingTurnMessages([fold2], [prevReply, optUser, stream], { excludedMessage: stream })

    expect(merged.map(message => message.id)).toEqual([fold2.id])
  })

  it('drops the optimistic user prompt on a truncated page even after reconcileResumeMessages promotes the stream onto a rowId-less fold', () => {
    // A tail page opening on an unpaired stored tool result hydrates with rowId === undefined.
    const fold2 = msg('history-synthetic-assistant-row-12', 'assistant', [tool('t2', 'todo_list')])
    const stream = msg(
      'assistant-stream-1',
      'assistant',
      [tool('t1', 'todo_list'), tool('t2', 'todo_list'), textPart('A1')],
      { pending: true }
    )

    const reconciled = reconcileDurableHistory([fold2], [optUser, stream])

    expect(reconciled.filter(message => message.role === 'user')).toEqual([])
    expect(reconciled.map(message => message.id)).toEqual([stream.id])
  })
})

describe('prose-less tool-only live turn reconciliation', () => {
  it('replaces a prose-less committed fold in place when the live stream covers its tools and advances mid-refresh', () => {
    const streamBefore = msg('assistant-stream-sid', 'assistant', [tool('c1'), tool('c2')], { pending: true })
    const streamAfter = msg('assistant-stream-sid', 'assistant', [tool('c1'), tool('c2'), tool('c3')], {
      pending: true
    })
    const fold = msg('history-row-102', 'assistant', [tool('c1'), tool('c2')], { rowId: 102 })

    const baseline = [prevReply, optUser, streamBefore]
    const reconciled = reconcileDurableHistory([prevReply, storedUser, fold], baseline)
    const overlaid = overlayConcurrentMessageChanges(reconciled, baseline, [prevReply, optUser, streamAfter])

    expect(overlaid.map(message => message.id)).toEqual([prevReply.id, storedUser.id, streamAfter.id])
    expect(overlaid[2].parts).toEqual(streamAfter.parts)
  })

  it('places a prose-less live stream on a newer committed fold when REST was ahead of the baseline', () => {
    const baselineStream = msg('assistant-stream-sid', 'assistant', [tool('c1')], { pending: true })
    const fold = msg('history-row-102', 'assistant', [tool('c1'), tool('c2')], { rowId: 102 })
    const aheadStream = msg('assistant-stream-sid', 'assistant', [tool('c1'), tool('c2'), tool('c3')], {
      pending: true
    })
    const behindStream = msg('assistant-stream-sid', 'assistant', [tool('c1'), tool('c2', 'terminal', 'ok')], {
      pending: true
    })

    const baseline = [prevReply, optUser, baselineStream]
    const reconciled = reconcileDurableHistory([prevReply, storedUser, fold], baseline)

    const overlaidAhead = overlayConcurrentMessageChanges(reconciled, baseline, [prevReply, optUser, aheadStream])
    expect(overlaidAhead.map(message => message.id)).toEqual([prevReply.id, storedUser.id, aheadStream.id])
    expect(overlaidAhead[2].parts.map(p => (p.type === 'tool-call' ? p.toolCallId : p.type))).toEqual([
      'c1',
      'c2',
      'c3'
    ])

    const foldFurther = msg('history-row-102', 'assistant', [tool('c1'), tool('c2'), tool('c4')], {
      rowId: 102
    })
    const reconciledFurther = reconcileDurableHistory([prevReply, storedUser, foldFurther], baseline)
    const overlaidBehind = overlayConcurrentMessageChanges(reconciledFurther, baseline, [
      prevReply,
      optUser,
      behindStream
    ])
    expect(overlaidBehind.map(message => message.id)).toEqual([prevReply.id, storedUser.id, behindStream.id])
    expect(overlaidBehind[2].parts.map(p => (p.type === 'tool-call' ? p.toolCallId : p.type))).toEqual([
      'c1',
      'c2',
      'c4'
    ])
  })

  it('does not collapse prose-less rows whose tool names differ on a reused toolCallId', () => {
    const stream = msg('assistant-stream-sid', 'assistant', [tool('call_0', 'terminal')], { pending: true })
    const fold = msg('history-row-102', 'assistant', [tool('call_0', 'read_file')], { rowId: 102 })

    const reconciled = reconcileDurableHistory([prevReply, storedUser, fold], [prevReply, optUser, stream])
    expect(reconciled.map(message => message.id)).toEqual([prevReply.id, storedUser.id, fold.id])

    const overlaid = overlayConcurrentMessageChanges(
      [prevReply, storedUser, fold],
      [prevReply],
      [prevReply, optUser, stream]
    )
    expect(overlaid.map(message => message.id)).toEqual([prevReply.id, storedUser.id, fold.id, stream.id])
  })

  it('preserves committed tool results when a live stream still shows an earlier call waiting', () => {
    const waiting = msg(
      'assistant-stream-sid',
      'assistant',
      [tool('c1', 'terminal', 'ok'), pendingTool('c2'), pendingTool('c3')],
      { pending: true }
    )
    const fold = msg(
      'history-row-102',
      'assistant',
      [tool('c1', 'terminal', 'ok'), tool('c2', 'terminal', 'done')],
      {
        rowId: 102
      }
    )

    const overlaid = overlayConcurrentMessageChanges(
      [prevReply, storedUser, fold],
      [prevReply, optUser, msg('assistant-stream-sid', 'assistant', [tool('c1')], { pending: true })],
      [prevReply, optUser, waiting]
    )

    expect(overlaid.map(message => message.id)).toEqual([prevReply.id, storedUser.id, waiting.id])
    const c2 = overlaid[2].parts.find(part => part.type === 'tool-call' && part.toolCallId === 'c2')
    expect(c2).toMatchObject({ result: 'done' })
    expect(overlaid[2].parts.map(part => (part.type === 'tool-call' ? part.toolCallId : part.type))).toEqual([
      'c1',
      'c2',
      'c3'
    ])
  })

  it('retains live completed tool results when adopting a stored prose-less superset', () => {
    const live = msg('assistant-stream-sid', 'assistant', [tool('c1', 'terminal', 'live-done')], { pending: true })
    const fold = msg('history-row-102', 'assistant', [pendingTool('c1'), tool('c2', 'terminal', 'stored-done')], {
      rowId: 102
    })

    const overlaid = overlayConcurrentMessageChanges(
      [prevReply, storedUser, fold],
      [prevReply, optUser, msg('assistant-stream-sid', 'assistant', [pendingTool('c1')], { pending: true })],
      [prevReply, optUser, live]
    )

    expect(overlaid.map(message => message.id)).toEqual([prevReply.id, storedUser.id, live.id])
    expect(overlaid[2].parts.find(part => part.type === 'tool-call' && part.toolCallId === 'c1')).toMatchObject({
      result: 'live-done'
    })
    expect(overlaid[2].parts.find(part => part.type === 'tool-call' && part.toolCallId === 'c2')).toMatchObject({
      result: 'stored-done'
    })
  })

  it('counts distinct occurrences for repeated same-name toolCallIds when choosing the superset', () => {
    const live = msg('assistant-stream-sid', 'assistant', [tool('call_0', 'terminal', 'first')], { pending: true })
    const fold = msg(
      'history-row-102',
      'assistant',
      [tool('call_0', 'terminal', 'first'), tool('call_0', 'terminal', 'second')],
      { rowId: 102 }
    )

    const overlaid = overlayConcurrentMessageChanges(
      [prevReply, storedUser, fold],
      [prevReply, optUser, msg('assistant-stream-sid', 'assistant', [pendingTool('call_0')], { pending: true })],
      [prevReply, optUser, live]
    )

    expect(overlaid.map(message => message.id)).toEqual([prevReply.id, storedUser.id, live.id])
    expect(overlaid[2].parts.map(part => (part.type === 'tool-call' ? part.result : part.type))).toEqual([
      'first',
      'second'
    ])

    // Does not claim a 2-call fold with a 1-call stream during durable reconciliation either.
    const reconciled = reconcileDurableHistory([prevReply, storedUser, fold], [prevReply, optUser, live])
    expect(reconciled.map(message => message.id)).toEqual([prevReply.id, storedUser.id, fold.id])
  })

  it('overlayConcurrentMessageChanges preserves finished tool results when a concurrent stream delta shares the same stream id', () => {
    const baseline = msg('assistant-stream-sid', 'assistant', [pendingTool('c1')], { pending: true })
    const next = msg('assistant-stream-sid', 'assistant', [tool('c1', 'terminal', 'passed')], { pending: true })
    const current = msg('assistant-stream-sid', 'assistant', [pendingTool('c1'), pendingTool('c2')], { pending: true })

    const overlaid = overlayConcurrentMessageChanges(
      [prevReply, storedUser, next],
      [prevReply, storedUser, baseline],
      [prevReply, storedUser, current]
    )

    expect(overlaid.map(message => message.id)).toEqual([prevReply.id, storedUser.id, current.id])
    expect(
      overlaid[2].parts.map(part => (part.type === 'tool-call' ? [part.toolCallId, part.result ?? null] : part.type))
    ).toEqual([
      ['c1', 'passed'],
      ['c2', null]
    ])
  })

  it('reconcileDurableHistory backfills live completed tool results into a waiting stored superset even when unchanged during overlay', () => {
    const live = msg('assistant-stream-sid', 'assistant', [tool('c1', 'terminal', 'live-done')], { pending: true })
    const fold = msg('history-row-102', 'assistant', [pendingTool('c1'), tool('c2', 'terminal', 'stored-done')], {
      rowId: 102
    })
    const baseline = [prevReply, optUser, live]

    const reconciled = reconcileDurableHistory([prevReply, storedUser, fold], baseline)
    expect(reconciled.map(message => message.id)).toEqual([prevReply.id, storedUser.id, fold.id])
    expect(reconciled[2].rowId).toBe(102)
    expect(reconciled[2].pending).not.toBe(true)
    expect(
      reconciled[2].parts.map(part => (part.type === 'tool-call' ? [part.toolCallId, part.result ?? null] : part.type))
    ).toEqual([
      ['c1', 'live-done'],
      ['c2', 'stored-done']
    ])

    const overlaid = overlayConcurrentMessageChanges(reconciled, baseline, baseline)
    expect(overlaid.map(message => message.id)).toEqual([prevReply.id, storedUser.id, fold.id])
    expect(
      overlaid[2].parts.map(part => (part.type === 'tool-call' ? [part.toolCallId, part.result ?? null] : part.type))
    ).toEqual([
      ['c1', 'live-done'],
      ['c2', 'stored-done']
    ])

    // Refreshing the same lagging page again with the non-pending fold as previous keeps c1 completed.
    const repeatReconciled = reconcileDurableHistory([prevReply, storedUser, fold], reconciled)
    expect(repeatReconciled.map(message => message.id)).toEqual([prevReply.id, storedUser.id, fold.id])
    expect(repeatReconciled[2].rowId).toBe(102)
    expect(repeatReconciled[2].pending).not.toBe(true)
    expect(
      repeatReconciled[2].parts.map(part =>
        part.type === 'tool-call' ? [part.toolCallId, part.result ?? null] : part.type
      )
    ).toEqual([
      ['c1', 'live-done'],
      ['c2', 'stored-done']
    ])

    // Symmetric partial completions merge while keeping authoritative identity and liveness.
    const partialLive = msg(
      'assistant-stream-sid',
      'assistant',
      [tool('c1', 'terminal', 'live-done'), pendingTool('c2')],
      {
        pending: true
      }
    )
    const partialReconciled = reconcileDurableHistory([prevReply, storedUser, fold], [prevReply, optUser, partialLive])
    expect(partialReconciled[2].id).toBe(fold.id)
    expect(partialReconciled[2].pending).not.toBe(true)
    expect(
      partialReconciled[2].parts.map(part =>
        part.type === 'tool-call' ? [part.toolCallId, part.result ?? null] : part.type
      )
    ).toEqual([
      ['c1', 'live-done'],
      ['c2', 'stored-done']
    ])

    // Shifted global ordinals still backfill when preserveLocalPendingTurnMessages aligns on prevReply.
    const earlierReply = msg('history-row-90', 'assistant', [textPart('older')], { rowId: 90 })
    const shifted = reconcileDurableHistory([prevReply, storedUser, fold], [earlierReply, prevReply, optUser, live])
    expect(shifted[2].id).toBe(fold.id)
    expect(
      shifted[2].parts.map(part => (part.type === 'tool-call' ? [part.toolCallId, part.result ?? null] : part.type))
    ).toEqual([
      ['c1', 'live-done'],
      ['c2', 'stored-done']
    ])

    // Already-complete stored row is preserved by reference when live carries no new results.
    const doneFold = msg('history-row-103', 'assistant', [tool('c1', 'terminal', 'stored-done')], { rowId: 103 })
    const waitingLive = msg('assistant-stream-sid', 'assistant', [pendingTool('c1')], { pending: true })
    const kept = reconcileDurableHistory([prevReply, storedUser, doneFold], [prevReply, optUser, waitingLive])
    expect(kept[2]).toBe(doneFold)

    // Repeat refresh keeps completed results when ordinals shift, on equal-size/superset/synthetic/sourceRowId folds,
    // and never leaks across distinct durable identities or unbound settled streams.
    const shiftedRepeat = reconcileDurableHistory([earlierReply, prevReply, storedUser, fold], reconciled)
    expect(
      shiftedRepeat[3].parts.map(part =>
        part.type === 'tool-call' ? [part.toolCallId, part.result ?? null] : part.type
      )
    ).toEqual([
      ['c1', 'live-done'],
      ['c2', 'stored-done']
    ])

    const trimmedRepeat = reconcileDurableHistory([prevReply, storedUser, fold], [earlierReply, ...reconciled])
    expect(
      trimmedRepeat[2].parts.map(part =>
        part.type === 'tool-call' ? [part.toolCallId, part.result ?? null] : part.type
      )
    ).toEqual([
      ['c1', 'live-done'],
      ['c2', 'stored-done']
    ])

    const singleFold = msg('history-row-104', 'assistant', [pendingTool('c1')], { rowId: 104 })
    const singleOnce = reconcileDurableHistory([prevReply, storedUser, singleFold], [prevReply, optUser, live])
    const singleTwice = reconcileDurableHistory([prevReply, storedUser, singleFold], singleOnce)
    expect(
      singleTwice[2].parts.map(part => (part.type === 'tool-call' ? [part.toolCallId, part.result ?? null] : part.type))
    ).toEqual([['c1', 'live-done']])

    const supersetLive = msg(
      'assistant-stream-sid',
      'assistant',
      [tool('c1', 'terminal', 'live-done'), pendingTool('c2'), tool('c3', 'terminal', 'live-third')],
      { pending: true }
    )
    const supersetOnce = reconcileDurableHistory([prevReply, storedUser, fold], [prevReply, optUser, supersetLive])
    const supersetTwice = reconcileDurableHistory([prevReply, storedUser, fold], supersetOnce)
    expect(
      supersetTwice[2].parts.map(part =>
        part.type === 'tool-call' ? [part.toolCallId, part.result ?? null] : part.type
      )
    ).toEqual([
      ['c1', 'live-done'],
      ['c2', 'stored-done'],
      ['c3', 'live-third']
    ])

    const syntheticFold = msg('history-synthetic-assistant-row-12', 'assistant', [
      pendingTool('c1'),
      tool('c2', 'terminal', 'stored-done')
    ])
    const syntheticOnce = reconcileDurableHistory([syntheticFold], [optUser, live])
    const syntheticTwice = reconcileDurableHistory([syntheticFold], syntheticOnce)
    expect(
      syntheticTwice[0].parts.map(part =>
        part.type === 'tool-call' ? [part.toolCallId, part.result ?? null] : part.type
      )
    ).toEqual([
      ['c1', 'live-done'],
      ['c2', 'stored-done']
    ])

    const sourceRowOnlyFold = msg('history-row-src-105', 'assistant', [
      { ...pendingTool('c1'), sourceRowId: 105 } as ChatMessagePart,
      tool('c2', 'terminal', 'stored-done')
    ])
    const sourceRowOnce = reconcileDurableHistory(
      [prevReply, storedUser, sourceRowOnlyFold],
      [prevReply, optUser, live]
    )
    const sourceRowTwice = reconcileDurableHistory(
      [prevReply, storedUser, { ...sourceRowOnlyFold, id: 'history-row-src-105-renamed' }],
      sourceRowOnce
    )
    expect(
      sourceRowTwice[2].parts.map(part =>
        part.type === 'tool-call' ? [part.toolCallId, part.result ?? null] : part.type
      )
    ).toEqual([
      ['c1', 'live-done'],
      ['c2', 'stored-done']
    ])

    const freshFold = msg(
      'history-row-102',
      'assistant',
      [tool('c1', 'terminal', 'server-done'), tool('c2', 'terminal', 'stored-done')],
      { rowId: 102 }
    )
    expect(reconcileDurableHistory([prevReply, storedUser, freshFold], reconciled)[2]).toBe(freshFold)

    const otherRowFold = { ...fold, rowId: 105 }
    expect(reconcileDurableHistory([prevReply, storedUser, otherRowFold], reconciled)[2]).toBe(otherRowFold)

    const otherSubUser = { ...storedUser, submissionId: REPEAT_SUB }
    expect(reconcileDurableHistory([prevReply, otherSubUser, fold], reconciled)[2]).toBe(fold)

    const rowIdLessSameId = msg(fold.id, 'assistant', fold.parts)
    expect(reconcileDurableHistory([prevReply, storedUser, rowIdLessSameId], reconciled)[2]).toBe(rowIdLessSameId)

    const otherSynthetic = msg('history-synthetic-assistant-row-99', 'assistant', syntheticFold.parts)
    expect(reconcileDurableHistory([otherSynthetic], syntheticOnce)[0]).toBe(otherSynthetic)

    const unboundSettled = msg('assistant-stream-old', 'assistant', [tool('c1', 'terminal', 'stale-done')], {
      pending: false
    })
    expect(reconcileDurableHistory([prevReply, storedUser, fold], [prevReply, storedUser, unboundSettled])[2]).toBe(
      fold
    )
    expect(
      reconcileDurableHistory([prevReply, storedUser, syntheticFold], [prevReply, storedUser, unboundSettled])[2]
    ).toBe(syntheticFold)

    // A partial tail fold with a different root rowId (103) must not inherit an earlier folded row (102).
    const multiRowFold = msg(
      'history-row-102',
      'assistant',
      [
        { ...tool('c1', 'terminal', 'one'), sourceRowId: 102 } as ChatMessagePart,
        { ...tool('c2', 'terminal', 'two'), sourceRowId: 103 } as ChatMessagePart
      ],
      { rowId: 102 }
    )
    const tailOnlyFold = msg(
      'history-row-103',
      'assistant',
      [{ ...pendingTool('c2'), sourceRowId: 103 } as ChatMessagePart],
      { rowId: 103 }
    )
    expect(reconcileDurableHistory([tailOnlyFold], [multiRowFold])[0]).toBe(tailOnlyFold)
  })

  it('aligns repeated toolCallIds to the suffix on truncated pages and to the prefix when anchored', () => {
    const liveTwo = msg(
      'assistant-stream-sid',
      'assistant',
      [tool('call_0', 'terminal', 'first'), pendingTool('call_0', 'terminal')],
      { pending: true }
    )
    const storedSecond = msg('history-row-200', 'assistant', [tool('call_0', 'terminal', 'second')], { rowId: 200 })

    // Truncated prompt-less page: the sole stored call_0 belongs to the second (waiting) occurrence.
    const truncated = reconcileDurableHistory([storedSecond], [optUser, liveTwo])
    expect(
      truncated[0].parts.map(part => (part.type === 'tool-call' ? [part.toolCallId, part.result ?? null] : part.type))
    ).toEqual([
      ['call_0', 'first'],
      ['call_0', 'second']
    ])

    // Anchored page: a lagging 1-call stored row belongs to the first call_0, leaving the second waiting.
    const storedFirst = msg('history-row-102', 'assistant', [tool('call_0', 'terminal', 'first')], { rowId: 102 })
    const anchoredLagging = reconcileDurableHistory([prevReply, storedUser, storedFirst], [prevReply, optUser, liveTwo])
    expect(
      anchoredLagging[2].parts.map(part =>
        part.type === 'tool-call' ? [part.toolCallId, part.result ?? null] : part.type
      )
    ).toEqual([
      ['call_0', 'first'],
      ['call_0', null]
    ])

    // Anchored superset: lagging live first call_0 backfills slot 0 without being consumed by completed slot 1.
    const storedSecondDoneFirst = msg(
      'history-row-102',
      'assistant',
      [pendingTool('call_0', 'terminal'), tool('call_0', 'terminal', 'second')],
      { rowId: 102 }
    )
    const liveFirstDone = msg('assistant-stream-sid', 'assistant', [tool('call_0', 'terminal', 'first')], {
      pending: true
    })
    const prefixBackfill = reconcileDurableHistory(
      [prevReply, storedUser, storedSecondDoneFirst],
      [prevReply, optUser, liveFirstDone]
    )
    expect(
      prefixBackfill[2].parts.map(part =>
        part.type === 'tool-call' ? [part.toolCallId, part.result ?? null] : part.type
      )
    ).toEqual([
      ['call_0', 'first'],
      ['call_0', 'second']
    ])

    // Multi-occurrence truncated suffix and distinct-args disambiguation.
    const liveThree = msg(
      'assistant-stream-sid',
      'assistant',
      [tool('call_0', 'terminal', 'first'), tool('call_0', 'terminal', 'second'), pendingTool('call_0', 'terminal')],
      { pending: true }
    )
    const storedTailTwo = msg(
      'history-row-201',
      'assistant',
      [tool('call_0', 'terminal', 'second'), tool('call_0', 'terminal', 'third')],
      { rowId: 201 }
    )
    const mergedTail = mergeToolOnlyTurn(liveThree, storedTailTwo, { storedTruncated: true })
    expect(mergedTail?.parts.map(part => (part.type === 'tool-call' ? (part.result ?? null) : part.type))).toEqual([
      'first',
      'second',
      'third'
    ])

    const storedLagTwo = msg(
      'history-row-202',
      'assistant',
      [tool('call_0', 'terminal', 'first'), tool('call_0', 'terminal', 'second')],
      { rowId: 202 }
    )
    const mergedLag = mergeToolOnlyTurn(liveThree, storedLagTwo, { storedTruncated: true })
    expect(mergedLag?.parts.map(part => (part.type === 'tool-call' ? (part.result ?? null) : part.type))).toEqual([
      'first',
      'second',
      null
    ])

    const callWithArgs = (cmd: string, result?: unknown): ChatMessagePart =>
      ({
        type: 'tool-call',
        toolCallId: 'call_0',
        toolName: 'terminal',
        args: { cmd },
        argsText: JSON.stringify({ cmd }),
        ...(result !== undefined ? { result } : {})
      }) as ChatMessagePart
    const liveArgs = msg(
      'assistant-stream-sid',
      'assistant',
      [callWithArgs('ls', 'one'), callWithArgs('pwd'), callWithArgs('date')],
      {
        pending: true
      }
    )
    const storedArgs = msg('history-row-203', 'assistant', [callWithArgs('pwd', 'two')], { rowId: 203 })
    const mergedArgs = mergeToolOnlyTurn(liveArgs, storedArgs, { storedTruncated: true })
    expect(mergedArgs?.parts.map(part => (part.type === 'tool-call' ? (part.result ?? null) : part.type))).toEqual([
      'one',
      'two',
      null
    ])

    // Missing middle occurrence with distinct args uses argument-compatible subsequence before ID-only slice.
    const storedThreeArgs = msg(
      'history-row-204',
      'assistant',
      [callWithArgs('ls'), callWithArgs('pwd'), callWithArgs('date', 'date-done')],
      { rowId: 204 }
    )
    const liveOuterTwo = msg(
      'assistant-stream-sid',
      'assistant',
      [callWithArgs('ls', 'ls-done'), callWithArgs('date', 'date-done')],
      { pending: true }
    )
    const reconciledGap = reconcileDurableHistory(
      [prevReply, storedUser, storedThreeArgs],
      [prevReply, optUser, liveOuterTwo]
    )
    expect(
      reconciledGap[2].parts.map(part =>
        part.type === 'tool-call'
          ? [(part.args as { cmd?: string }).cmd, part.toolCallId, part.result ?? null]
          : part.type
      )
    ).toEqual([
      ['ls', 'call_0', 'ls-done'],
      ['pwd', 'call_0', null],
      ['date', 'call_0', 'date-done']
    ])

    // Same ordering applies when storedTruncated is true and the result-aware matcher misses.
    const liveThreeGap = msg(
      'assistant-stream-sid',
      'assistant',
      [callWithArgs('ls'), callWithArgs('pwd'), callWithArgs('date', 'live-date')],
      { pending: true }
    )
    const storedOuterTwo = msg(
      'history-row-205',
      'assistant',
      [callWithArgs('ls', 'ls-done'), callWithArgs('date', 'stored-date')],
      { rowId: 205 }
    )
    const mergedGapTruncated = mergeToolOnlyTurn(liveThreeGap, storedOuterTwo, { storedTruncated: true })
    expect(
      mergedGapTruncated?.parts.map(part =>
        part.type === 'tool-call'
          ? [(part.args as { cmd?: string }).cmd, part.toolCallId, part.result ?? null]
          : part.type
      )
    ).toEqual([
      ['ls', 'call_0', 'ls-done'],
      ['pwd', 'call_0', null],
      ['date', 'call_0', 'live-date']
    ])
  })

  it('rejects text-fallback matching and tool-only placement across conflicting submissionIds', () => {
    const oldUser = msg('history-row-1', 'user', [textPart('run the release checks')], {
      rowId: 1,
      submissionId: 'old-sub'
    })
    const legacyUser = msg('history-row-1', 'user', [textPart('run the release checks')], { rowId: 1 })
    const oldFold = msg('history-row-2', 'assistant', [tool('call_0', 'terminal', 'old-result')], { rowId: 2 })
    const newOpt = msg('user-new-sub', 'user', [textPart('run the release checks')])
    const newStream = msg('assistant-stream-new', 'assistant', [pendingTool('call_0', 'terminal')], { pending: true })

    expect(optimisticUserMatchesCommitted(newOpt, oldUser)).toBe(false)
    expect(optimisticUserMatchesCommitted(newOpt, legacyUser)).toBe(true)
    expect(
      optimisticUserMatchesCommitted(
        { ...newOpt, attachmentRefs: ['a.png'] },
        { ...oldUser, attachmentRefs: ['a.png'] }
      )
    ).toBe(false)
    expect(
      optimisticUserMatchesCommitted(newOpt, {
        ...oldUser,
        submissionIds: ['old-sub', 'new-sub']
      })
    ).toBe(true)

    expect(pageReplyCommittingLiveRow([oldUser, oldFold], () => true, newStream, [oldUser, newOpt, newStream])).toBe(-1)
    expect(preserveLocalPendingTurnMessages([oldUser, oldFold], [newOpt]).map(message => message.id)).toEqual([
      oldUser.id,
      oldFold.id,
      newOpt.id
    ])

    const reconciled = reconcileDurableHistory([oldUser, oldFold], [newOpt])
    const overlaid = overlayConcurrentMessageChanges(reconciled, [newOpt], [newOpt, newStream])
    expect(overlaid.map(message => message.id)).toEqual([oldUser.id, oldFold.id, newOpt.id, newStream.id])
    expect(overlaid[1].parts).toEqual(oldFold.parts)
    expect(
      overlaid[3].parts.map(part => (part.type === 'tool-call' ? [part.toolCallId, part.result ?? null] : part.type))
    ).toEqual([['call_0', null]])

    const directOverlay = overlayConcurrentMessageChanges(
      [oldUser, oldFold],
      [oldUser, newOpt],
      [oldUser, newOpt, newStream]
    )
    expect(directOverlay.map(message => message.id)).toEqual([oldUser.id, oldFold.id, newStream.id])
    expect(
      directOverlay[2].parts.map(part =>
        part.type === 'tool-call' ? [part.toolCallId, part.result ?? null] : part.type
      )
    ).toEqual([['call_0', null]])

    // Conflicting prompt submission also keeps an earlier turn's fold from being overwritten by a reused call_0.
    const doneNewStream = msg('assistant-stream-new', 'assistant', [tool('call_0', 'terminal', 'new-result')], {
      pending: true
    })
    const separateTurns = reconcileDurableHistory([oldUser, oldFold], [oldUser, newOpt, doneNewStream])
    expect(separateTurns.map(message => message.id)).toEqual([oldUser.id, oldFold.id, newOpt.id, doneNewStream.id])
    expect(separateTurns[1].parts).toEqual(oldFold.parts)

    // And does not copy attachmentRefs from a distinct submission onto the older user row.
    const [reconciledOldUser] = reconcileResumeMessages([oldUser], [{ ...newOpt, attachmentRefs: ['a.png'] }])
    expect(reconciledOldUser.attachmentRefs).toBeUndefined()
  })

  it('backfills completed tool results into the exact submission turn on a first shifted-ordinal durable refresh (A1)', () => {
    const userA = msg('history-row-10', 'user', [textPart('first prompt')], { rowId: 10, submissionId: REPEAT_SUB })
    const legacyUserA = msg('history-row-10', 'user', [textPart('first prompt')], { rowId: 10 })
    const replyA = msg('history-row-11', 'assistant', [textPart('reply A')], { rowId: 11 })
    const replyATool = msg('history-row-11', 'assistant', [pendingTool('c0')], { rowId: 11 })
    const foldB = msg('history-row-102', 'assistant', [pendingTool('c1'), tool('c2', 'terminal', 'stored-done')], {
      rowId: 102
    })
    const liveB = msg('assistant-stream-sid', 'assistant', [tool('c1', 'terminal', 'live-done')], { pending: true })
    const partSummary = (message: ChatMessage) =>
      message.parts.map(part => (part.type === 'tool-call' ? [part.toolCallId, part.result ?? null] : part.type))

    const reconciled = reconcileDurableHistory([userA, replyA, storedUser, foldB], [optUser, liveB])
    expect(reconciled.map(message => message.id)).toEqual([userA.id, replyA.id, storedUser.id, foldB.id])
    expect(reconciled[1]).toBe(replyA)
    expect(reconciled[3].rowId).toBe(102)
    expect(reconciled[3].pending).not.toBe(true)
    expect(partSummary(reconciled[3])).toEqual([
      ['c1', 'live-done'],
      ['c2', 'stored-done']
    ])

    // Also works when the earlier shifted prompt lacks submissionId metadata and had a tool-only reply.
    const withLegacyA = reconcileDurableHistory([legacyUserA, replyATool, storedUser, foldB], [optUser, liveB])
    expect(withLegacyA.map(message => message.id)).toEqual([legacyUserA.id, replyATool.id, storedUser.id, foldB.id])
    expect(withLegacyA[1]).toBe(replyATool)
    expect(partSummary(withLegacyA[3])).toEqual([
      ['c1', 'live-done'],
      ['c2', 'stored-done']
    ])

    // Preserves extra waiting calls when the unbound stream is a superset of the submission's fold.
    const waitingFoldB = msg('history-row-102', 'assistant', [pendingTool('c1')], { rowId: 102 })
    const supersetLiveB = msg(
      'assistant-stream-sid',
      'assistant',
      [tool('c1', 'terminal', 'live-done'), pendingTool('c2')],
      { pending: true }
    )
    const superset = reconcileDurableHistory([userA, replyA, storedUser, waitingFoldB], [optUser, supersetLiveB])
    expect(superset.map(message => message.id)).toEqual([userA.id, replyA.id, storedUser.id, waitingFoldB.id])
    expect(superset[3].pending).toBe(true)
    expect(partSummary(superset[3])).toEqual([
      ['c1', 'live-done'],
      ['c2', null]
    ])

    // Keeps already-complete folds by reference and rejects unbound settled streams or ambiguous twin folds.
    const doneFoldB = msg(
      'history-row-102',
      'assistant',
      [tool('c1', 'terminal', 'server-done'), tool('c2', 'terminal', 'stored-done')],
      { rowId: 102 }
    )
    expect(reconcileDurableHistory([userA, replyA, storedUser, doneFoldB], [optUser, liveB])[3]).toBe(doneFoldB)

    const settledLiveB = { ...liveB, pending: false }
    expect(reconcileDurableHistory([userA, replyA, storedUser, foldB], [optUser, settledLiveB])[3]).toBe(foldB)

    const twinFoldB = msg('history-row-103', 'assistant', [pendingTool('c1')], { rowId: 103 })
    const notice = msg('sys-1', 'system', [textPart('note')])
    const ambiguous = reconcileDurableHistory([userA, replyA, storedUser, foldB, notice, twinFoldB], [optUser, liveB])
    expect(ambiguous[3]).toBe(foldB)
    expect(ambiguous[5]).toBe(twinFoldB)

    // Truncated REST page opening on an earlier assistant without a preceding prompt:
    // the exact submission anchor for optUser still rejects that pre-anchor row so
    // it neither consumes the ordinal slot nor steals c1 from storedUser's fold.
    const earlierProse = msg('history-row-9', 'assistant', [textPart('earlier truncated reply')], { rowId: 9 })
    const truncatedProse = reconcileDurableHistory([earlierProse, storedUser, foldB], [optUser, liveB])
    expect(truncatedProse.map(message => message.id)).toEqual([earlierProse.id, storedUser.id, foldB.id])
    expect(truncatedProse[0]).toBe(earlierProse)
    expect(truncatedProse[2].rowId).toBe(102)
    expect(truncatedProse[2].pending).not.toBe(true)
    expect(partSummary(truncatedProse[2])).toEqual([
      ['c1', 'live-done'],
      ['c2', 'stored-done']
    ])

    const earlierTool = msg('history-row-9', 'assistant', [pendingTool('c1')], { rowId: 9 })
    const truncatedTool = reconcileDurableHistory([earlierTool, storedUser, foldB], [optUser, liveB])
    expect(truncatedTool.map(message => message.id)).toEqual([earlierTool.id, storedUser.id, foldB.id])
    expect(truncatedTool[0]).toBe(earlierTool)
    expect(truncatedTool[0].pending).not.toBe(true)
    expect(partSummary(truncatedTool[2])).toEqual([
      ['c1', 'live-done'],
      ['c2', 'stored-done']
    ])

    const truncatedDirect = preserveLocalPendingTurnMessages([earlierTool, storedUser, foldB], [optUser, liveB])
    expect(truncatedDirect[0]).toBe(earlierTool)
    expect(partSummary(truncatedDirect[2])).toEqual([
      ['c1', 'live-done'],
      ['c2', 'stored-done']
    ])

    const truncatedPendingOnly = reconcileDurableHistory([earlierProse, storedUser], [optUser, liveB])
    expect(truncatedPendingOnly.map(message => message.id)).toEqual([earlierProse.id, storedUser.id, liveB.id])
    expect(truncatedPendingOnly[0]).toBe(earlierProse)
  })

  it('retains backfilled tool results across successive direct background-refresh compositions (A2)', () => {
    const bgRefresh = (page: ChatMessage[], previous: ChatMessage[]) =>
      preserveLocalPendingTurnMessages(graftRefreshedTailOntoBackfill(page, previous), previous)
    const makeLaggingFold = () =>
      msg('history-row-102', 'assistant', [pendingTool('c1'), tool('c2', 'terminal', 'stored-done')], { rowId: 102 })
    const live = msg('assistant-stream-sid', 'assistant', [tool('c1', 'terminal', 'live-done')], { pending: true })
    const partSummary = (message: ChatMessage) =>
      message.parts.map(part => (part.type === 'tool-call' ? [part.toolCallId, part.result ?? null] : part.type))

    const afterFirst = bgRefresh([prevReply, storedUser, makeLaggingFold()], [prevReply, optUser, live])
    expect(afterFirst[2].id).toBe('history-row-102')
    expect(afterFirst[2].pending).not.toBe(true)
    expect(partSummary(afterFirst[2])).toEqual([
      ['c1', 'live-done'],
      ['c2', 'stored-done']
    ])

    const afterSecond = bgRefresh([prevReply, storedUser, makeLaggingFold()], afterFirst)
    expect(afterSecond[2].id).toBe('history-row-102')
    expect(afterSecond[2].pending).not.toBe(true)
    expect(partSummary(afterSecond[2])).toEqual([
      ['c1', 'live-done'],
      ['c2', 'stored-done']
    ])

    // Also retains after an initial reconcileDurableHistory pass, across shifted ordinals, and on equal-size folds.
    const durableFirst = reconcileDurableHistory([prevReply, storedUser, makeLaggingFold()], [prevReply, optUser, live])
    const afterMixed = bgRefresh([prevReply, storedUser, makeLaggingFold()], durableFirst)
    expect(partSummary(afterMixed[2])).toEqual([
      ['c1', 'live-done'],
      ['c2', 'stored-done']
    ])

    const earlierReply = msg('history-row-90', 'assistant', [textPart('older')], { rowId: 90 })
    const afterShifted = bgRefresh([earlierReply, prevReply, storedUser, makeLaggingFold()], afterFirst)
    expect(partSummary(afterShifted[3])).toEqual([
      ['c1', 'live-done'],
      ['c2', 'stored-done']
    ])

    const makeSingleFold = () => msg('history-row-104', 'assistant', [pendingTool('c1')], { rowId: 104 })
    const singleFirst = bgRefresh([prevReply, storedUser, makeSingleFold()], [prevReply, optUser, live])
    const singleSecond = bgRefresh([prevReply, storedUser, makeSingleFold()], singleFirst)
    expect(partSummary(singleSecond[2])).toEqual([['c1', 'live-done']])

    // Respects authoritative completed results by reference, conflicting submissions, and excludedMessage.
    const freshFold = msg(
      'history-row-102',
      'assistant',
      [tool('c1', 'terminal', 'server-done'), tool('c2', 'terminal', 'stored-done')],
      { rowId: 102 }
    )
    expect(bgRefresh([prevReply, storedUser, freshFold], afterFirst)[2]).toBe(freshFold)

    const otherSubFold = makeLaggingFold()
    expect(bgRefresh([prevReply, { ...storedUser, submissionId: REPEAT_SUB }, otherSubFold], afterFirst)[2]).toBe(
      otherSubFold
    )

    const excludedBound = { ...live, rowId: 102 }
    const untouchedFold = makeLaggingFold()
    expect(
      preserveLocalPendingTurnMessages([prevReply, storedUser, untouchedFold], [prevReply, optUser, excludedBound], {
        excludedMessage: excludedBound
      })[2]
    ).toBe(untouchedFold)
  })

  it('rejects contradictory non-empty tool arguments on unanchored matches while keeping missing-arg fallback (A3)', () => {
    const call = (argsText: string, args: Record<string, unknown>, result?: unknown): ChatMessagePart =>
      ({
        type: 'tool-call',
        toolCallId: 'call_0',
        toolName: 'terminal',
        args,
        argsText,
        ...(result !== undefined ? { result } : {})
      }) as ChatMessagePart

    const livePwdWait = msg('assistant-stream-sid', 'assistant', [call('{"cmd":"pwd"}', { cmd: 'pwd' })], {
      pending: true
    })
    const livePwdDone = msg('assistant-stream-sid', 'assistant', [call('{"cmd":"pwd"}', { cmd: 'pwd' }, 'pwd-done')], {
      pending: true
    })
    const storedLsDone = msg('history-row-200', 'assistant', [call('{"cmd":"ls"}', { cmd: 'ls' }, 'ls-done')], {
      rowId: 200
    })
    const storedLsWait = msg('history-row-200', 'assistant', [call('{"cmd":"ls"}', { cmd: 'ls' })], { rowId: 200 })

    expect(mergeToolOnlyTurn(livePwdWait, storedLsDone, { storedTruncated: true })).toBeNull()
    const storedSupersetMismatch = msg(
      'history-row-200',
      'assistant',
      [call('{"cmd":"ls"}', { cmd: 'ls' }), call('{"cmd":"date"}', { cmd: 'date' })],
      { rowId: 200 }
    )
    expect(mergeToolOnlyTurn(livePwdDone, storedSupersetMismatch, { storedTruncated: true })).toBeNull()

    // Unanchored durable reconciliation must not replace ls with pwd or vice versa.
    expect(reconcileDurableHistory([storedLsDone], [optUser, livePwdWait])[0]).toBe(storedLsDone)
    expect(reconcileDurableHistory([storedLsWait], [optUser, livePwdDone])[0]).toBe(storedLsWait)

    // Missing/empty args still fall back to ID matching while preserving known non-empty args.
    const storedMissingArgs = msg('history-row-201', 'assistant', [call('{ }', {}, 'pwd-done')], { rowId: 201 })
    const mergedMissing = mergeToolOnlyTurn(livePwdWait, storedMissingArgs, { storedTruncated: true })
    expect(mergedMissing?.parts[0]).toMatchObject({
      toolCallId: 'call_0',
      args: { cmd: 'pwd' },
      argsText: '{"cmd":"pwd"}',
      result: 'pwd-done'
    })

    // Reordered JSON object keys remain compatible on an unanchored match.
    const liveReordered = msg('assistant-stream-sid', 'assistant', [call('{"b":1,"a":2}', { b: 1, a: 2 })], {
      pending: true
    })
    const storedReordered = msg('history-row-202', 'assistant', [call('{"a":2,"b":1}', { a: 2, b: 1 }, 'same-args')], {
      rowId: 202
    })
    expect(mergeToolOnlyTurn(liveReordered, storedReordered, { storedTruncated: true })?.parts[0]).toMatchObject({
      result: 'same-args'
    })

    // Wildcard empty args do not block an exact-args sibling occurrence in the same subset.
    const livePair = msg(
      'assistant-stream-sid',
      'assistant',
      [call('{"cmd":"ls"}', { cmd: 'ls' }, 'ls-done'), call('{"cmd":"pwd"}', { cmd: 'pwd' })],
      { pending: true }
    )
    const storedPairWithWildcard = msg(
      'history-row-203',
      'assistant',
      [call('{}', {}, 'wild-done'), call('{"cmd":"ls"}', { cmd: 'ls' }, 'ls-done')],
      { rowId: 203 }
    )
    const mergedPair = mergeToolOnlyTurn(livePair, storedPairWithWildcard, { storedTruncated: true })
    expect(mergedPair?.parts).toEqual([
      call('{"cmd":"ls"}', { cmd: 'ls' }, 'ls-done'),
      call('{"cmd":"pwd"}', { cmd: 'pwd' }, 'wild-done')
    ])
  })

  it('reserves exact argument matches before wildcards in the unanchored greedy fallback (A5)', () => {
    const call = (argsText: string, args: Record<string, unknown>, result?: unknown): ChatMessagePart =>
      ({
        type: 'tool-call',
        toolCallId: 'call_0',
        toolName: 'terminal',
        args,
        argsText,
        ...(result !== undefined ? { result } : {})
      }) as ChatMessagePart

    // Reverse scan (preferSuffix): wildcard on stored must not consume live pwd before explicit stored pwd.
    const liveWaiting = msg(
      'assistant-stream-sid',
      'assistant',
      [call('{"cmd":"ls"}', { cmd: 'ls' }), call('{"cmd":"pwd"}', { cmd: 'pwd' })],
      { pending: true }
    )
    const storedWildcardTail = msg(
      'history-row-204',
      'assistant',
      [call('{"cmd":"pwd"}', { cmd: 'pwd' }, 'pwd-done'), call('{}', {}, 'wild-done')],
      { rowId: 204 }
    )
    expect(mergeToolOnlyTurn(liveWaiting, storedWildcardTail, { storedTruncated: true })?.parts).toEqual([
      call('{"cmd":"ls"}', { cmd: 'ls' }, 'wild-done'),
      call('{"cmd":"pwd"}', { cmd: 'pwd' }, 'pwd-done')
    ])

    // Symmetric reverse scan: wildcard on live must not steal explicit stored pwd from live pwd.
    const liveWildcardTail = msg(
      'assistant-stream-sid',
      'assistant',
      [call('{"cmd":"pwd"}', { cmd: 'pwd' }), call('{}', {})],
      { pending: true }
    )
    const storedExplicit = msg(
      'history-row-205',
      'assistant',
      [call('{"cmd":"ls"}', { cmd: 'ls' }, 'ls-done'), call('{"cmd":"pwd"}', { cmd: 'pwd' }, 'pwd-done')],
      { rowId: 205 }
    )
    expect(mergeToolOnlyTurn(liveWildcardTail, storedExplicit, { storedTruncated: true })?.parts).toEqual([
      call('{"cmd":"pwd"}', { cmd: 'pwd' }, 'pwd-done'),
      call('{"cmd":"ls"}', { cmd: 'ls' }, 'ls-done')
    ])

    // Wildcards on both sides: one-sided exact-to-wildcard pairs must be reserved before wildcard-to-wildcard.
    const storedBothWild = msg(
      'history-row-206',
      'assistant',
      [call('{"cmd":"ls"}', { cmd: 'ls' }, 'ls-done'), call('{}', {}, 'wild-done')],
      { rowId: 206 }
    )
    expect(mergeToolOnlyTurn(liveWildcardTail, storedBothWild, { storedTruncated: true })?.parts).toEqual([
      call('{"cmd":"pwd"}', { cmd: 'pwd' }, 'wild-done'),
      call('{"cmd":"ls"}', { cmd: 'ls' }, 'ls-done')
    ])

    // Forward scan (stored strict superset): reserves exact args for both live-wildcard and stored-wildcard layouts.
    const liveWildcardHead = msg(
      'assistant-stream-sid',
      'assistant',
      [call('{}', {}, 'wild-done'), call('{"cmd":"pwd"}', { cmd: 'pwd' }, 'pwd-done')],
      { pending: true }
    )
    const storedSupersetExplicit = msg(
      'history-row-207',
      'assistant',
      [
        call('{"cmd":"pwd"}', { cmd: 'pwd' }),
        call('{"cmd":"ls"}', { cmd: 'ls' }),
        call('{"cmd":"date"}', { cmd: 'date' }, 'date-done')
      ],
      { rowId: 207 }
    )
    expect(mergeToolOnlyTurn(liveWildcardHead, storedSupersetExplicit, { storedTruncated: true })?.parts).toEqual([
      call('{"cmd":"pwd"}', { cmd: 'pwd' }, 'pwd-done'),
      call('{"cmd":"ls"}', { cmd: 'ls' }, 'wild-done'),
      call('{"cmd":"date"}', { cmd: 'date' }, 'date-done')
    ])

    const liveExplicitDone = msg(
      'assistant-stream-sid',
      'assistant',
      [call('{"cmd":"pwd"}', { cmd: 'pwd' }, 'pwd-done'), call('{"cmd":"ls"}', { cmd: 'ls' }, 'ls-done')],
      { pending: true }
    )
    const storedSupersetWildcardHead = msg(
      'history-row-208',
      'assistant',
      [call('{}', {}), call('{"cmd":"pwd"}', { cmd: 'pwd' }), call('{"cmd":"date"}', { cmd: 'date' }, 'date-done')],
      { rowId: 208 }
    )
    expect(mergeToolOnlyTurn(liveExplicitDone, storedSupersetWildcardHead, { storedTruncated: true })?.parts).toEqual([
      call('{"cmd":"ls"}', { cmd: 'ls' }, 'ls-done'),
      call('{"cmd":"pwd"}', { cmd: 'pwd' }, 'pwd-done'),
      call('{"cmd":"date"}', { cmd: 'date' }, 'date-done')
    ])

    // Canonicalized JSON keys match in the exact pass before wildcards.
    const liveCanonical = msg(
      'assistant-stream-sid',
      'assistant',
      [call('{"cmd":"ls"}', { cmd: 'ls' }), call('{"b":1,"a":2}', { b: 1, a: 2 })],
      { pending: true }
    )
    const storedCanonical = msg(
      'history-row-209',
      'assistant',
      [call('{"a":2,"b":1}', { a: 2, b: 1 }, 'reordered-done'), call('{}', {}, 'wild-done')],
      { rowId: 209 }
    )
    expect(mergeToolOnlyTurn(liveCanonical, storedCanonical, { storedTruncated: true })?.parts).toEqual([
      call('{"cmd":"ls"}', { cmd: 'ls' }, 'wild-done'),
      call('{"a":2,"b":1}', { a: 2, b: 1 }, 'reordered-done')
    ])
  })

  it('excludes excludedMessage from keepWaitingToolCallsRunning while keeping truncated-page prompt coverage (A4)', () => {
    const userA = msg('history-row-1', 'user', [textPart('run the release checks')], {
      rowId: 1,
      submissionId: 'old-sub'
    })
    const foldAWaiting = msg('history-row-2', 'assistant', [pendingTool('call_0', 'terminal')], { rowId: 2 })
    const optB = msg('user-new-sub', 'user', [textPart('run the release checks')])
    const streamBWaiting = msg('assistant-stream-new', 'assistant', [pendingTool('call_0', 'terminal')], {
      pending: true
    })

    const merged = preserveLocalPendingTurnMessages([userA, foldAWaiting], [optB, streamBWaiting], {
      committedMessages: [userA, foldAWaiting],
      excludedMessage: streamBWaiting
    })
    expect(merged.map(message => message.id)).toEqual([userA.id, foldAWaiting.id, optB.id])
    expect(merged[1].pending).not.toBe(true)

    // On a truncated page, the excluded stream still covers optB without marking the unanswered stored fold pending.
    const truncated = preserveLocalPendingTurnMessages([foldAWaiting], [optB, streamBWaiting], {
      committedMessages: [foldAWaiting],
      excludedMessage: streamBWaiting
    })
    expect(truncated.map(message => message.id)).toEqual([foldAWaiting.id])
    expect(truncated[0].pending).not.toBe(true)

    // A non-excluded pending assistant still keeps its own waiting call running.
    const streamAWaiting = msg('assistant-stream-old', 'assistant', [pendingTool('call_0', 'terminal')], {
      pending: true
    })
    const withOwnWaiting = preserveLocalPendingTurnMessages(
      [userA, foldAWaiting],
      [userA, streamAWaiting, optB, streamBWaiting],
      { committedMessages: [userA, foldAWaiting], excludedMessage: streamBWaiting }
    )
    expect(withOwnWaiting[1].pending).toBe(true)
  })
})
