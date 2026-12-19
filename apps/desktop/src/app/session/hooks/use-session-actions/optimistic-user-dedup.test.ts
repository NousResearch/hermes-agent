import { describe, expect, it } from 'vitest'

import { graftRefreshedTailOntoBackfill } from '@/app/chat/transcript-backfill'
import { type ChatMessage, type ChatMessagePart, textPart } from '@/lib/chat-messages'

import { overlayConcurrentMessageChanges, preserveLocalPendingTurnMessages, reconcileDurableHistory } from './utils'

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
})
