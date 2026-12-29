// @vitest-environment jsdom
import { MessageRepository } from '@assistant-ui/core/internal'
import { renderHook } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { type ChatMessage, toChatMessages } from '@/lib/chat-messages'
import { syncRepositoryIncrementally } from '@/lib/incremental-external-store-runtime'
import type { SessionMessage } from '@/types/hermes'

import { useRuntimeMessageRepository } from './runtime-repository'
import {
  graftRefreshedTailOntoBackfill,
  mergeNewerTranscriptPage,
  mergeOlderTranscriptPage
} from './transcript-backfill'

const text = (id: string, role: ChatMessage['role'], body: string): ChatMessage => ({
  id,
  role,
  parts: [{ type: 'text', text: body }]
})

/** The repository the runtime drives — it throws on a duplicate link. */
const feedToRepository = (repository: ExportedRepository) => {
  const runtime = { repository: new MessageRepository() } as unknown as Parameters<
    typeof syncRepositoryIncrementally
  >[0]

  return syncRepositoryIncrementally(runtime, repository)
}

type ExportedRepository = ReturnType<typeof useRuntimeMessageRepository>

const rows = (
  [
    { id: 1, role: 'user', content: 'Run both' },
    {
      id: 2,
      role: 'assistant',
      content: '',
      tool_calls: ['a', 'b'].map(id => ({
        id,
        type: 'function',
        function: { name: 'terminal', arguments: JSON.stringify({ command: `echo ${id}` }) }
      }))
    },
    {
      id: 3,
      role: 'tool',
      tool_name: 'terminal',
      tool_call_id: 'b',
      content: 'beta',
      content_truncated: true
    },
    { id: 4, role: 'tool', tool_name: 'terminal', tool_call_id: 'a', content: 'alpha' },
    { id: 5, role: 'assistant', content: 'Both finished' },
    { id: 6, role: 'user', content: 'Next' }
  ] satisfies SessionMessage[]
).map(row => ({ ...row, timestamp: row.id, session_id: 'chat' }))

describe('useRuntimeMessageRepository', () => {
  it('keeps distinct renderer keys when a clipped read loses the earlier use of a producer id', () => {
    const invoke = (id: number, command: string): SessionMessage => ({
      id,
      timestamp: id,
      role: 'assistant',
      content: '',
      tool_calls: [
        { id: 'tc', type: 'function', function: { name: 'terminal', arguments: JSON.stringify({ command }) } }
      ]
    })
    const prefix = toChatMessages([
      rows[0],
      invoke(2, 'first'),
      { ...rows[2], tool_call_id: 'tc' },
      invoke(4, 'second')
    ])
    const output = { ...rows[3], id: 5, timestamp: 5, tool_call_id: 'tc' }
    const answer = { ...rows[4], id: 6, timestamp: 6 }
    const joined = mergeOlderTranscriptPage(toChatMessages([output, answer]), prefix)
    const { result, rerender } = renderHook((m: ChatMessage[]) => useRuntimeMessageRepository(m, 'chat'), {
      initialProps: joined
    })
    const commands = () =>
      result.current.messages.flatMap(({ message }) =>
        (message.content as ChatMessage['parts']).flatMap(p =>
          p.type === 'tool-call' ? [[p.toolCallId, p.args?.command, p.result]] : []
        )
      )
    const second = commands()[1][0] as string
    expect(second).not.toBe('tc')
    rerender(toChatMessages([{ ...output, content: 'updated' }, answer]))
    expect(commands()).toEqual([
      ['tc', 'first', 'beta'],
      [second, 'second', 'updated']
    ])

    // A real producer id can have exactly the spelling of a generated display key.
    rerender(joined)
    rerender(toChatMessages([{ ...output, tool_call_id: second }, answer]))
    expect(commands()).toEqual([[second, undefined, 'alpha']])
  })

  it.each(['earlier', 'later'])('keeps one copy of each saved command when paging %s and refreshing', direction => {
    const prefix = toChatMessages(rows.slice(0, 2))
    const page = toChatMessages(rows.slice(2))
    const before = structuredClone(page)
    const { result, rerender } = renderHook(
      (messages: ChatMessage[]) => useRuntimeMessageRepository(messages, 'chat'),
      { initialProps: toChatMessages(rows) }
    )
    const commands = () =>
      result.current.messages.flatMap(({ message }) =>
        (message.content as ChatMessage['parts']).flatMap(part =>
          part.type === 'tool-call' ? [[part.args?.command, part.result, part.resultRowId]] : []
        )
      )
    const saved = [
      ['echo a', 'alpha', undefined],
      ['echo b', 'beta', 3]
    ]

    // First a clipped, display-only recovery. Then let the real calls meet their results.
    rerender(page)
    expect(commands()).toEqual(saved)
    const joined =
      direction === 'earlier' ? mergeOlderTranscriptPage(page, prefix) : mergeNewerTranscriptPage(prefix, page)
    rerender(joined)
    expect(commands()).toEqual(saved)
    expect(page).toEqual(before)
    const paired = joined.flatMap(m => m.parts.filter(p => p.type === 'tool-call'))
    expect(paired.map(p => p.storedResultRowId)).toEqual([4, 3])
    expect(paired.some(p => p.unpairedStoredToolResult || p.startsResultPage)).toBe(false)
    expect(paired[0]).not.toHaveProperty('resultRowId')

    const clipped = toChatMessages(rows.slice(3))
    const snapshot = structuredClone(clipped)
    rerender(clipped)
    expect(commands()).toEqual(saved)
    expect(clipped).toEqual(snapshot)
    rerender(joined)
    rerender([{ ...clipped[0], afterHiddenPrompt: true }, ...clipped.slice(1)])
    expect(commands()).toEqual([[undefined, 'alpha', undefined]])
    rerender(joined.map(m => (m.rowId === 5 ? { ...m, afterHiddenPrompt: true } : m)))
    rerender(clipped)
    expect(commands()).toEqual([[undefined, 'alpha', undefined]])

    // The same reply without a shared physical result must not borrow this batch.
    rerender(joined)
    rerender(toChatMessages([{ ...rows[3], id: 40 }, ...rows.slice(4)]))
    expect(commands()).toEqual([[undefined, 'alpha', undefined]])
    rerender(joined)

    // A shorter reread starts at a's result. It supplies fresh output, not a second invocation.
    let held = joined
    for (const content_truncated of [true, false]) {
      const tail = toChatMessages([{ ...rows[3], content: 'new', content_truncated }, ...rows.slice(4)])
      held = graftRefreshedTailOntoBackfill(tail, held)
      rerender(held)
      expect(commands()).toEqual([['echo a', 'new', content_truncated ? 4 : undefined], saved[1]])
      expect(held.reduce((n, m) => n + (m.serverRowSpan ?? 1), 0)).toBe(rows.length)
      expect(() => feedToRepository(result.current)).not.toThrow()
    }
  })

  it('keeps saved commands in call order on a clipped reread without changing the selected or live parts', () => {
    const held = toChatMessages(rows)
    const live: ChatMessage = {
      id: 'stream',
      role: 'assistant',
      pending: true,
      afterHiddenPrompt: true,
      parts: [{ type: 'tool-call', toolCallId: 'a', toolName: 'terminal', args: {}, argsText: '{}' }]
    }
    const clipped = [...toChatMessages(rows.slice(3)), live]
    const before = structuredClone(clipped)
    const { result, rerender } = renderHook(({ messages, scope }) => useRuntimeMessageRepository(messages, scope), {
      initialProps: { messages: held, scope: 'one' }
    })
    const commands = () =>
      result.current.messages.flatMap(({ message }) =>
        (message.content as readonly ChatMessage['parts'][number][]).flatMap(part =>
          part.type === 'tool-call' ? [[part.toolCallId, part.args?.command, part.result, part.resultRowId]] : []
        )
      )
    const saved = [
      ['a', 'echo a', 'alpha', undefined],
      ['b', 'echo b', 'beta', 3]
    ]
    expect(commands()).toEqual(saved)
    for (const messages of [clipped, structuredClone(clipped)]) {
      rerender({ messages, scope: 'one' })
      expect(commands()).toEqual([...saved, ['a', undefined, undefined, undefined]])
      expect(result.current.headId).toBe('stream')
      expect(messages).toEqual(before)
    }

    // An older, unrelated partial page may be mounted ahead of this one.
    const older = toChatMessages([
      { ...rows[3], id: 17 },
      { ...rows[4], id: 18 }
    ])
    rerender({ messages: [...older, ...clipped], scope: 'one' })
    expect(commands().slice(1, 3)).toEqual(saved)

    // The same provider call ID in a different physical row isn't overlap.
    const moved = toChatMessages([{ ...rows[3], id: 40 }, ...rows.slice(4)])
    rerender({ messages: moved, scope: 'one' })
    expect(commands()).toEqual([['a', undefined, 'alpha', undefined]])

    rerender({ messages: held, scope: 'one' })
    rerender({ messages: clipped, scope: 'two' })
    expect(commands()).toEqual([
      ['a', undefined, 'alpha', undefined],
      ['a', undefined, undefined, undefined]
    ])
  })

  it.each(['reasoning', 'earlier orphan', 'regenerated answer'])('keeps the paired batch with %s', scenario => {
    const reasoning = scenario === 'reasoning'
    const answer = { ...rows[4], reasoning: reasoning ? 'old reasoning' : undefined }
    const first = scenario === 'earlier orphan' ? { ...rows[3], id: 1, tool_call_id: 'z' } : rows[0]
    const full = toChatMessages([first, ...rows.slice(1, 4), answer, rows[5]])
    const refreshed = toChatMessages([
      rows[3],
      { ...answer, reasoning: reasoning ? 'new reasoning' : undefined },
      rows[5]
    ])
    let held = full
    let clipped = refreshed

    if (scenario === 'regenerated answer') {
      const branchGroupId = 'retry'
      held = graftRefreshedTailOntoBackfill(full, [
        full[0],
        { ...text('old', 'assistant', 'Earlier reply'), branchGroupId, hidden: true },
        { ...full[1], branchGroupId },
        full[2]
      ])
      clipped = graftRefreshedTailOntoBackfill(refreshed, held)
      expect(clipped.find(m => m.rowId === 5)?.branchGroupId).toBe(branchGroupId)
    }

    const { result, rerender } = renderHook((messages: ChatMessage[]) => useRuntimeMessageRepository(messages, 'one'), {
      initialProps: held
    })
    rerender(clipped)
    const parts = result.current.messages.flatMap(({ message }) => message.content as ChatMessage['parts'])
    expect(parts.filter(p => p.type === 'tool-call').map(p => p.args?.command)).toEqual(['echo a', 'echo b'])
    if (reasoning) {
      expect(parts.filter(p => p.type === 'reasoning').map(p => p.text)).toEqual(['new reasoning'])
    }
  })

  it('emits each id once when the transcript repeats one', () => {
    const { result } = renderHook(() =>
      useRuntimeMessageRepository([
        text('user-1', 'user', 'hi'),
        text('assistant-1', 'assistant', 'hello'),
        text('user-1', 'user', 'hi')
      ])
    )

    const ids = result.current.messages.map(item => item.message.id)

    expect(ids).toEqual(['user-1', 'assistant-1'])
  })

  it('builds a repository the runtime can link without throwing', () => {
    const { result } = renderHook(() =>
      useRuntimeMessageRepository([
        text('user-1', 'user', 'hi'),
        text('assistant-stream-1', 'assistant', 'partial'),
        text('assistant-stream-1', 'assistant', 'partial'),
        text('user-2', 'user', 'more')
      ])
    )

    expect(feedToRepository(result.current).map(item => item.id)).toEqual(['user-1', 'assistant-stream-1', 'user-2'])
  })

  it('anchors a branch group to its fork point, and a windowed cut keeps it', () => {
    // Branch groups record their fork parent the first time they are seen. A
    // window that started mid-group would anchor the survivors to whatever
    // preceded them instead — selectTranscriptWindow aligns the cut so the
    // whole group arrives together (#55191).
    const branch = (id: string): ChatMessage => ({
      ...text(id, 'assistant', 'branch'),
      branchGroupId: 'group-1'
    })

    const messages = [text('user-1', 'user', 'hi'), branch('a-1'), branch('a-2'), text('user-2', 'user', 'more')]

    const { result } = renderHook(() => useRuntimeMessageRepository(messages))

    const parents = new Map(result.current.messages.map(item => [item.message.id, item.parentId]))

    expect(parents.get('a-1')).toBe('user-1')
    expect(parents.get('a-2')).toBe('user-1')

    // The same group fed as a window that begins AT the group start keeps the
    // fork intact (parent becomes null: the group is now the transcript root).
    const { result: windowed } = renderHook(() => useRuntimeMessageRepository(messages.slice(1)))

    const windowedParents = new Map(windowed.current.messages.map(item => [item.message.id, item.parentId]))

    expect(windowedParents.get('a-1')).toBe(windowedParents.get('a-2'))
  })

  it('renames a duplicated toolCallId within one message instead of crashing useResources (#87857)', () => {
    // The streaming path can append the same tool call twice inside ONE message
    // (optimistic write racing the authoritative event). @assistant-ui/tap's
    // useResources throws on duplicate resource keys, so the repository must
    // never emit two parts of one message keyed by the same `toolCallId-<id>`.
    const duplicated: ChatMessage = {
      id: 'assistant-dup',
      role: 'assistant',
      parts: [
        { type: 'text', text: 'running…' },
        { type: 'tool-call', toolCallId: 'call_00_DUP', toolName: 'terminal', args: {}, argsText: '' },
        {
          type: 'tool-call',
          toolCallId: 'call_00_DUP',
          toolName: 'terminal',
          args: { done: true },
          argsText: '{"done":true}'
        }
      ] as ChatMessage['parts']
    }

    const { result } = renderHook(() => useRuntimeMessageRepository([text('user-1', 'user', 'go'), duplicated]))

    const assistant = result.current.messages.find(item => item.message.id === 'assistant-dup')
    expect(assistant).toBeDefined()

    const toolParts = (assistant!.message.content as readonly { type: string; toolCallId?: string }[]).filter(
      part => part.type === 'tool-call'
    )

    expect(toolParts).toHaveLength(2)
    expect(new Set(toolParts.map(part => part.toolCallId)).size).toBe(2)

    // And the runtime can link it end to end without throwing.
    expect(feedToRepository(result.current).map(item => item.id)).toEqual(['user-1', 'assistant-dup'])
  })

  it('drops the carried-over copy when coalescing folds a repeated toolCallId into one message (#87857)', () => {
    // Two individually-clean rows can share a toolCallId (structural carry-over
    // re-attaching a cached row's calls while the same turn also exists as a
    // committed row). Per-row that is harmless — assistant-ui's key space is
    // per-message — but coalesceToolOnlyAssistants folds the tool-only
    // follow-up into its predecessor, which used to manufacture the duplicate
    // key. The fold must drop the copy the predecessor already carries while
    // keeping the genuinely-new call.
    const tool = (toolCallId: string): ChatMessage['parts'][number] =>
      ({ type: 'tool-call', toolCallId, toolName: 'terminal', args: {}, argsText: '' }) as ChatMessage['parts'][number]

    const committed: ChatMessage = {
      id: 'committed-49-assistant',
      role: 'assistant',
      parts: [{ type: 'text', text: 'working' }, tool('call-a'), tool('call-b')] as ChatMessage['parts']
    }

    const streamed: ChatMessage = {
      id: 'assistant-stream-49',
      role: 'assistant',
      parts: [tool('call-b'), tool('call-c')] as ChatMessage['parts']
    }

    const { result } = renderHook(() =>
      useRuntimeMessageRepository([text('user-1', 'user', 'go'), committed, streamed])
    )

    const assistant = result.current.messages.find(item => item.message.id === 'committed-49-assistant')
    expect(assistant).toBeDefined()

    const ids = (assistant!.message.content as readonly { type: string; toolCallId?: string }[])
      .filter(part => part.type === 'tool-call')
      .map(part => part.toolCallId)

    // call-b appears once, call-c (genuinely new) survives the fold.
    expect(ids).toEqual(['call-a', 'call-b', 'call-c'])

    expect(feedToRepository(result.current).map(item => item.id)).toEqual(['user-1', 'committed-49-assistant'])
  })

  it('leaves a toolCallId repeated across DIFFERENT non-folded messages untouched', () => {
    // anthropic_messages-mode providers (e.g. Kimi) number tool_use blocks per
    // API response — `terminal_0` legitimately recurs on every turn. The key
    // space is per-message, so cross-message repeats are NOT collisions and
    // must never be renamed (renaming would defeat the identity cache and
    // churn re-renders on every stream delta).
    const turn = (n: number): ChatMessage[] => [
      text(`user-${n}`, 'user', 'go'),
      {
        id: `assistant-${n}`,
        role: 'assistant',
        parts: [
          { type: 'text', text: 'ok' },
          { type: 'tool-call', toolCallId: 'terminal_0', toolName: 'terminal', args: {}, argsText: '' }
        ] as ChatMessage['parts']
      }
    ]

    const { result } = renderHook(() => useRuntimeMessageRepository([...turn(1), ...turn(2)]))

    for (const id of ['assistant-1', 'assistant-2']) {
      const item = result.current.messages.find(entry => entry.message.id === id)

      const ids = (item!.message.content as readonly { type: string; toolCallId?: string }[])
        .filter(part => part.type === 'tool-call')
        .map(part => part.toolCallId)

      expect(ids).toEqual(['terminal_0'])
    }

    expect(feedToRepository(result.current).map(item => item.id)).toEqual([
      'user-1',
      'assistant-1',
      'user-2',
      'assistant-2'
    ])
  })
})
