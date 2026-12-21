// @vitest-environment jsdom
import { renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ClientSessionState } from '@/app/types'
import type * as HermesModule from '@/hermes'
import { textPart } from '@/lib/chat-messages'
import { createClientSessionState } from '@/lib/chat-runtime'
import { setSessions } from '@/store/session'
import { sessionTileDelegate } from '@/store/session-states'

import { clearSingleFlightSessionResumeState } from '../../session/hooks/use-prompt-actions/single-flight-resume'

import { useSessionTileDelegate } from './use-session-tile-delegate'

vi.mock('@/hermes', async importActual => ({
  ...(await importActual<typeof HermesModule>()),
  getLatestSessionMessages: vi.fn(async () => ({ messages: [], session_id: '' })),
  getOlderSessionMessages: vi.fn(async () => ({ messages: [], session_id: '' }))
}))

const { getLatestSessionMessages, getOlderSessionMessages } = await import('@/hermes')

function renderTile(
  requestGateway: ReturnType<typeof vi.fn>,
  options: {
    runtimeIdByStoredSessionIdRef?: { current: Map<string, string> }
    sessionStateByRuntimeIdRef?: { current: Map<string, unknown> }
    updateSessionState?: ReturnType<typeof vi.fn>
  } = {}
) {
  renderHook(() =>
    useSessionTileDelegate({
      archiveSession: vi.fn(async () => undefined),
      branchLoadedSession: vi.fn(async () => false) as never,
      branchStoredSession: vi.fn(async () => undefined),
      executeSlashCommand: vi.fn(async () => undefined) as never,
      removeSession: vi.fn(async () => undefined),
      requestGateway: requestGateway as never,
      runtimeIdByStoredSessionIdRef: (options.runtimeIdByStoredSessionIdRef ?? { current: new Map() }) as never,
      sessionStateByRuntimeIdRef: (options.sessionStateByRuntimeIdRef ?? { current: new Map() }) as never,
      updateSessionState: (options.updateSessionState ?? vi.fn()) as never
    })
  )
}

describe('useSessionTileDelegate resumeTile deduplication', () => {
  beforeEach(() => {
    clearSingleFlightSessionResumeState()
    setSessions([])
    vi.mocked(getLatestSessionMessages).mockClear()
  })

  afterEach(() => {
    clearSingleFlightSessionResumeState()
    setSessions([])
  })

  it.each([true, false])('keeps one stream on a truncated tile refresh (prior reply: %s)', async prior => {
    const sub = '11111111-2222-4333-8444-555555555555'
    const stream = {
      id: 'assistant-stream-trunc',
      role: 'assistant' as const,
      pending: true,
      parts: [
        { type: 'tool-call' as const, toolCallId: 'c1', toolName: 'terminal', args: {}, argsText: '{}', result: 'ok' },
        { type: 'tool-call' as const, toolCallId: 'c2', toolName: 'terminal', args: {}, argsText: '{}', result: 'ok' }
      ]
    }
    const initial = {
      ...createClientSessionState('stored-trunc', [
        ...(prior ? [{ id: 'r-10', role: 'assistant' as const, rowId: 10, parts: [textPart('prev')] }] : []),
        { id: `user-${sub}`, role: 'user', parts: [textPart('run the release checks')] },
        stream
      ]),
      busy: true,
      streamId: stream.id
    }
    const states = { current: new Map<string, ClientSessionState>([['rt-trunc', initial]]) }
    const update = vi.fn((_id: string, updater: (state: ClientSessionState) => ClientSessionState) => {
      const next = updater(states.current.get(_id)!)
      states.current.set(_id, next)

      return next
    })

    // Tail page contains only the later tool call c2; the older user row fell off
    // and paging back returns empty (simulating the overlap cap / transient miss).
    vi.mocked(getLatestSessionMessages).mockResolvedValueOnce({
      session_id: 'stored-trunc',
      messages: [
        {
          id: 200,
          role: 'assistant',
          content: '',
          timestamp: 200,
          tool_calls: [{ id: 'c2', type: 'function', function: { name: 'terminal', arguments: '{}' } }]
        },
        { id: 201, role: 'tool', content: 'ok', tool_call_id: 'c2', tool_name: 'terminal', timestamp: 201 }
      ],
      pagination: { limit: 120, offset: 0, order: 'latest', returned: 2, has_more: false }
    } as never)
    vi.mocked(getOlderSessionMessages).mockResolvedValue({ session_id: 'stored-trunc', messages: [] } as never)

    renderTile(vi.fn(), {
      runtimeIdByStoredSessionIdRef: { current: new Map([['stored-trunc', 'rt-trunc']]) },
      sessionStateByRuntimeIdRef: states,
      updateSessionState: update
    })

    await sessionTileDelegate()!.resumeTile('stored-trunc', { refreshTranscript: true })
    const refreshed = states.current.get('rt-trunc')!
    vi.mocked(getOlderSessionMessages).mockReset()
    expect(refreshed.messages.some(message => message.id === `user-${sub}`)).toBe(false)
    expect(refreshed.messages.map(message => message.id)).toEqual([stream.id])
    expect(refreshed.messages[0]).toMatchObject({ pending: true, parts: stream.parts })
  })

  it('guards unanchored truncated tile merge on waiting results, user rows, ambiguity, and prose-only rows', async () => {
    const sub = '11111111-2222-4333-8444-555555555555'
    const runCase = async (
      streamParts: ClientSessionState['messages'][number]['parts'],
      messages: Record<string, unknown>[],
      idSuffix: string
    ) => {
      const stream = {
        id: `assistant-stream-${idSuffix}`,
        role: 'assistant' as const,
        pending: true,
        parts: streamParts
      }
      const initial = {
        ...createClientSessionState(`stored-${idSuffix}`, [
          { id: `user-${sub}`, role: 'user', parts: [textPart('run the release checks')] },
          stream
        ]),
        busy: true,
        streamId: stream.id
      }
      const states = { current: new Map<string, ClientSessionState>([[`rt-${idSuffix}`, initial]]) }
      const update = vi.fn((_id: string, updater: (state: ClientSessionState) => ClientSessionState) => {
        const next = updater(states.current.get(_id)!)
        states.current.set(_id, next)

        return next
      })
      vi.mocked(getLatestSessionMessages).mockResolvedValueOnce({
        session_id: `stored-${idSuffix}`,
        messages,
        pagination: { limit: 120, offset: 0, order: 'latest', returned: messages.length, has_more: false }
      } as never)
      vi.mocked(getOlderSessionMessages).mockResolvedValue({ session_id: `stored-${idSuffix}`, messages: [] } as never)
      renderTile(vi.fn(), {
        runtimeIdByStoredSessionIdRef: { current: new Map([[`stored-${idSuffix}`, `rt-${idSuffix}`]]) },
        sessionStateByRuntimeIdRef: states,
        updateSessionState: update
      })
      await sessionTileDelegate()!.resumeTile(`stored-${idSuffix}`, { refreshTranscript: true })
      vi.mocked(getOlderSessionMessages).mockReset()

      return states.current.get(`rt-${idSuffix}`)!.messages
    }

    const c1Done = {
      type: 'tool-call' as const,
      toolCallId: 'c1',
      toolName: 'terminal',
      args: {},
      argsText: '{}',
      result: 'ok'
    }
    const c2Wait = { type: 'tool-call' as const, toolCallId: 'c2', toolName: 'terminal', args: {}, argsText: '{}' }
    const c2Done = { ...c2Wait, result: 'done' }
    const storedTool = (id: number, callId: string, result: string) => [
      {
        id,
        role: 'assistant',
        content: '',
        timestamp: id,
        tool_calls: [{ id: callId, type: 'function', function: { name: 'terminal', arguments: '{}' } }]
      },
      { id: id + 1, role: 'tool', content: result, tool_call_id: callId, tool_name: 'terminal', timestamp: id + 1 }
    ]

    // 1. Backfills finished REST result when WS still shows c2 waiting.
    const backfilled = await runCase([c1Done, c2Wait], storedTool(200, 'c2', 'done'), 'bf')
    expect(backfilled.map(message => message.id)).toEqual(['assistant-stream-bf'])
    expect(backfilled[0].parts).toEqual([c1Done, expect.objectContaining({ toolCallId: 'c2', result: 'done' })])

    // 2. Does not merge into an unanchored fold when persisted still carries a user row.
    const withUser = await runCase(
      [c1Done, c2Done],
      [{ id: 190, role: 'user', content: 'earlier prompt', timestamp: 190 }, ...storedTool(200, 'c2', 'done')],
      'usr'
    )
    expect(withUser.filter(message => message.role === 'assistant').map(message => message.id)).toEqual([
      expect.not.stringContaining('assistant-stream-'),
      'assistant-stream-usr'
    ])

    // 3. Does not merge arbitrarily when two separate folds on the prompt-less page match.
    const ambiguous = await runCase(
      [c1Done, c2Done],
      [
        ...storedTool(200, 'c1', 'ok'),
        { id: 205, role: 'system', content: 'notice', timestamp: 205 },
        ...storedTool(210, 'c2', 'done')
      ],
      'amb'
    )
    expect(ambiguous.filter(message => message.id === 'assistant-stream-amb')).toHaveLength(1)
    expect(ambiguous.filter(message => message.role === 'assistant')).toHaveLength(3)

    // 4. Does not promote an unanchored older prose-identical row into stream.id by ordinal.
    const prose = await runCase(
      [textPart('Done.')],
      [{ id: 150, role: 'assistant', content: 'Done.', timestamp: 150 }],
      'prose'
    )
    expect(prose.filter(message => message.id === 'assistant-stream-prose')).toHaveLength(1)
    expect(prose.some(message => message.rowId === 150 && message.id !== 'assistant-stream-prose')).toBe(true)
  })

  it('anchors a warm tile stream by submissionId when the same prompt text appears twice', async () => {
    const sub = '11111111-2222-4333-8444-555555555555'
    const stream = {
      id: 'assistant-stream-repeat',
      role: 'assistant' as const,
      pending: true,
      parts: [textPart('Running')]
    }
    const initial = {
      ...createClientSessionState('stored-repeat', [
        { id: 'u-1', role: 'user', rowId: 1, parts: [textPart('run the release checks')] },
        { id: 'a-2', role: 'assistant', rowId: 2, parts: [textPart('First done')] },
        { id: `user-${sub}`, role: 'user', parts: [textPart('run the release checks')] },
        stream
      ]),
      busy: true,
      streamId: stream.id
    }
    const states = { current: new Map<string, ClientSessionState>([['rt-repeat', initial]]) }
    const update = vi.fn((_id: string, updater: (state: ClientSessionState) => ClientSessionState) => {
      const next = updater(states.current.get(_id)!)
      states.current.set(_id, next)

      return next
    })

    vi.mocked(getLatestSessionMessages).mockResolvedValueOnce({
      session_id: 'stored-repeat',
      messages: [
        {
          id: 1,
          role: 'user',
          content: 'run the release checks',
          timestamp: 1,
          display_metadata: { submission_id: 'old' }
        },
        { id: 2, role: 'assistant', content: 'First done', timestamp: 2 },
        {
          id: 3,
          role: 'user',
          content: 'run the release checks',
          timestamp: 3,
          display_metadata: { submission_id: sub }
        },
        { id: 4, role: 'assistant', content: 'Running now', timestamp: 4 }
      ]
    } as never)

    renderTile(vi.fn(), {
      runtimeIdByStoredSessionIdRef: { current: new Map([['stored-repeat', 'rt-repeat']]) },
      sessionStateByRuntimeIdRef: states,
      updateSessionState: update
    })

    await sessionTileDelegate()!.resumeTile('stored-repeat', { refreshTranscript: true })
    const refreshed = states.current.get('rt-repeat')!
    expect(refreshed.messages.filter(message => message.role === 'user')).toHaveLength(2)
    expect(
      refreshed.messages
        .filter(message => message.role === 'assistant')
        .map(message => [message.id, message.parts.map(part => ('text' in part ? part.text : '')).join('')])
    ).toEqual([
      [expect.any(String), 'First done'],
      [stream.id, 'Running now']
    ])
  })

  it('preserves finished REST tool results when anchoring a prose-less tool-only tile stream', async () => {
    const sub = '11111111-2222-4333-8444-555555555555'
    const stream = {
      id: 'assistant-stream-tools',
      role: 'assistant' as const,
      pending: true,
      parts: [{ type: 'tool-call' as const, toolCallId: 'c1', toolName: 'terminal', args: {}, argsText: '{}' }]
    }
    const initial = {
      ...createClientSessionState('stored-tools', [
        { id: 'u-1', role: 'user', rowId: 1, parts: [textPart('run the release checks')] },
        { id: 'a-2', role: 'assistant', rowId: 2, parts: [textPart('First done')] },
        { id: `user-${sub}`, role: 'user', parts: [textPart('run the release checks')] },
        stream
      ]),
      busy: true,
      streamId: stream.id
    }
    const states = { current: new Map<string, ClientSessionState>([['rt-tools', initial]]) }
    const update = vi.fn((_id: string, updater: (state: ClientSessionState) => ClientSessionState) => {
      const next = updater(states.current.get(_id)!)
      states.current.set(_id, next)

      return next
    })

    vi.mocked(getLatestSessionMessages).mockResolvedValueOnce({
      session_id: 'stored-tools',
      messages: [
        {
          id: 1,
          role: 'user',
          content: 'run the release checks',
          timestamp: 1,
          display_metadata: { submission_id: 'old' }
        },
        { id: 2, role: 'assistant', content: 'First done', timestamp: 2 },
        {
          id: 3,
          role: 'user',
          content: 'run the release checks',
          timestamp: 3,
          display_metadata: { submission_id: sub }
        },
        {
          id: 4,
          role: 'assistant',
          content: '',
          timestamp: 4,
          tool_calls: [{ id: 'c1', type: 'function', function: { name: 'terminal', arguments: '{}' } }]
        },
        { id: 5, role: 'tool', content: 'passed', tool_call_id: 'c1', tool_name: 'terminal', timestamp: 5 }
      ]
    } as never)

    renderTile(vi.fn(), {
      runtimeIdByStoredSessionIdRef: { current: new Map([['stored-tools', 'rt-tools']]) },
      sessionStateByRuntimeIdRef: states,
      updateSessionState: update
    })

    await sessionTileDelegate()!.resumeTile('stored-tools', { refreshTranscript: true })
    const reply = states.current.get('rt-tools')!.messages.find(message => message.id === stream.id)
    expect(reply?.parts.find(part => part.type === 'tool-call' && part.toolCallId === 'c1')).toMatchObject({
      result: 'passed'
    })

    // Concurrent resume: REST finishes c1 while the socket appends c2 with c1 still waiting.
    states.current.set('rt-tools', initial)
    let release!: (value: never) => void
    let started!: () => void
    const fetching = new Promise<void>(resolve => {
      started = resolve
    })
    vi.mocked(getLatestSessionMessages).mockImplementationOnce(() => {
      started()

      return new Promise(resolve => {
        release = resolve
      })
    })
    const refreshing = sessionTileDelegate()!.resumeTile('stored-tools', { refreshTranscript: true })
    await fetching
    states.current.set('rt-tools', {
      ...initial,
      messages: [
        ...initial.messages.slice(0, 3),
        {
          ...stream,
          parts: [
            ...stream.parts,
            { type: 'tool-call' as const, toolCallId: 'c2', toolName: 'terminal', args: {}, argsText: '{}' }
          ]
        }
      ]
    })
    release({
      session_id: 'stored-tools',
      messages: [
        {
          id: 1,
          role: 'user',
          content: 'run the release checks',
          timestamp: 1,
          display_metadata: { submission_id: 'old' }
        },
        { id: 2, role: 'assistant', content: 'First done', timestamp: 2 },
        {
          id: 3,
          role: 'user',
          content: 'run the release checks',
          timestamp: 3,
          display_metadata: { submission_id: sub }
        },
        {
          id: 4,
          role: 'assistant',
          content: '',
          timestamp: 4,
          tool_calls: [{ id: 'c1', type: 'function', function: { name: 'terminal', arguments: '{}' } }]
        },
        { id: 5, role: 'tool', content: 'passed', tool_call_id: 'c1', tool_name: 'terminal', timestamp: 5 }
      ]
    } as never)
    await refreshing
    const concurrent = states.current.get('rt-tools')!.messages.find(message => message.id === stream.id)
    expect(concurrent?.parts.find(part => part.type === 'tool-call' && part.toolCallId === 'c1')).toMatchObject({
      result: 'passed'
    })
    expect(concurrent?.parts.map(part => (part.type === 'tool-call' ? part.toolCallId : part.type))).toEqual([
      'c1',
      'c2'
    ])
  })

  it('backfills the second repeated call_0 on a truncated warm tile refresh without falsely filling an anchored lagging refresh', async () => {
    const sub = '11111111-2222-4333-8444-555555555555'
    const runRefresh = async (idSuffix: string, firstResult: string, storedResult: string, includePrompt: boolean) => {
      const stream = {
        id: `assistant-stream-${idSuffix}`,
        role: 'assistant' as const,
        pending: true,
        parts: [
          {
            type: 'tool-call' as const,
            toolCallId: 'call_0',
            toolName: 'terminal',
            args: {},
            argsText: '{}',
            result: firstResult
          },
          { type: 'tool-call' as const, toolCallId: 'call_0', toolName: 'terminal', args: {}, argsText: '{}' }
        ]
      }
      const initial = {
        ...createClientSessionState(`stored-${idSuffix}`, [
          { id: `user-${sub}`, role: 'user', parts: [textPart('run the release checks')] },
          stream
        ]),
        busy: true,
        streamId: stream.id
      }
      const states = { current: new Map<string, ClientSessionState>([[`rt-${idSuffix}`, initial]]) }
      const update = vi.fn((_id: string, updater: (state: ClientSessionState) => ClientSessionState) => {
        const next = updater(states.current.get(_id)!)
        states.current.set(_id, next)

        return next
      })
      const messages = [
        ...(includePrompt
          ? [
              {
                id: 199,
                role: 'user',
                content: 'run the release checks',
                timestamp: 199,
                display_metadata: { submission_id: sub }
              }
            ]
          : []),
        {
          id: 200,
          role: 'assistant',
          content: '',
          timestamp: 200,
          tool_calls: [{ id: 'call_0', type: 'function', function: { name: 'terminal', arguments: '{}' } }]
        },
        { id: 201, role: 'tool', content: storedResult, tool_call_id: 'call_0', tool_name: 'terminal', timestamp: 201 }
      ]
      vi.mocked(getLatestSessionMessages).mockResolvedValueOnce({
        session_id: `stored-${idSuffix}`,
        messages,
        pagination: { limit: 120, offset: 0, order: 'latest', returned: messages.length, has_more: false }
      } as never)
      vi.mocked(getOlderSessionMessages).mockResolvedValue({ session_id: `stored-${idSuffix}`, messages: [] } as never)
      renderTile(vi.fn(), {
        runtimeIdByStoredSessionIdRef: { current: new Map([[`stored-${idSuffix}`, `rt-${idSuffix}`]]) },
        sessionStateByRuntimeIdRef: states,
        updateSessionState: update
      })
      await sessionTileDelegate()!.resumeTile(`stored-${idSuffix}`, { refreshTranscript: true })
      vi.mocked(getOlderSessionMessages).mockReset()

      return states.current.get(`rt-${idSuffix}`)!.messages.find(message => message.id === stream.id)
    }

    const truncated = await runRefresh('dup-trunc', 'first', 'second', false)
    expect(truncated?.parts.map(part => (part.type === 'tool-call' ? (part.result ?? null) : part.type))).toEqual([
      'first',
      'second'
    ])

    const truncatedSame = await runRefresh('dup-same', 'ok', 'ok', false)
    expect(truncatedSame?.parts.map(part => (part.type === 'tool-call' ? (part.result ?? null) : part.type))).toEqual([
      'ok',
      'ok'
    ])

    const anchored = await runRefresh('dup-anch', 'first', 'first', true)
    expect(anchored?.parts.map(part => (part.type === 'tool-call' ? (part.result ?? null) : part.type))).toEqual([
      'first',
      null
    ])
  })

  it.each([true, false])(
    'does not anchor a repeated prompt onto an earlier submission with a conflicting submissionId (cached prior turn: %s)',
    async hasPriorTurn => {
      const stream = {
        id: 'assistant-stream-new',
        role: 'assistant' as const,
        pending: true,
        parts: [{ type: 'tool-call' as const, toolCallId: 'call_0', toolName: 'terminal', args: {}, argsText: '{}' }]
      }
      const initial = {
        ...createClientSessionState('stored-conflict', [
          ...(hasPriorTurn
            ? [
                {
                  id: 'u-1',
                  role: 'user' as const,
                  rowId: 1,
                  submissionId: 'old-sub',
                  parts: [textPart('run the release checks')]
                },
                {
                  id: 'a-2',
                  role: 'assistant' as const,
                  rowId: 2,
                  parts: [
                    {
                      type: 'tool-call' as const,
                      toolCallId: 'call_0',
                      toolName: 'terminal',
                      args: {},
                      argsText: '{}',
                      result: 'old-result'
                    }
                  ]
                }
              ]
            : []),
          { id: 'user-new-sub', role: 'user', parts: [textPart('run the release checks')] },
          stream
        ]),
        busy: true,
        streamId: stream.id
      }
      const states = { current: new Map<string, ClientSessionState>([['rt-conflict', initial]]) }
      const update = vi.fn((_id: string, updater: (state: ClientSessionState) => ClientSessionState) => {
        const next = updater(states.current.get(_id)!)
        states.current.set(_id, next)

        return next
      })
      vi.mocked(getLatestSessionMessages).mockResolvedValueOnce({
        session_id: 'stored-conflict',
        messages: [
          {
            id: 1,
            role: 'user',
            content: 'run the release checks',
            timestamp: 1,
            display_metadata: { submission_id: 'old-sub' }
          },
          {
            id: 2,
            role: 'assistant',
            content: '',
            timestamp: 2,
            tool_calls: [{ id: 'call_0', type: 'function', function: { name: 'terminal', arguments: '{}' } }]
          },
          { id: 3, role: 'tool', content: 'old-result', tool_call_id: 'call_0', tool_name: 'terminal', timestamp: 3 }
        ]
      } as never)

      renderTile(vi.fn(), {
        runtimeIdByStoredSessionIdRef: { current: new Map([['stored-conflict', 'rt-conflict']]) },
        sessionStateByRuntimeIdRef: states,
        updateSessionState: update
      })

      await sessionTileDelegate()!.resumeTile('stored-conflict', { refreshTranscript: true })
      const refreshed = states.current.get('rt-conflict')!
      expect(refreshed.messages.filter(message => message.role === 'user').map(message => message.id)).toEqual([
        expect.not.stringContaining('user-new-sub'),
        'user-new-sub'
      ])
      const assistants = refreshed.messages.filter(message => message.role === 'assistant')
      expect(assistants).toHaveLength(2)
      expect(assistants[0].id).not.toBe(stream.id)
      expect(assistants[0].parts[0]).toMatchObject({ toolCallId: 'call_0', result: 'old-result' })
      expect(assistants[1].id).toBe(stream.id)
      expect(assistants[1].parts[0]).toMatchObject({ toolCallId: 'call_0' })
      expect('result' in assistants[1].parts[0] ? assistants[1].parts[0].result : undefined).toBeUndefined()
    }
  )

  it('does not replace an unanchored truncated tile stream whose reused call_0 has contradictory args (A3)', async () => {
    const runTruncated = async (idSuffix: string, storedArgs: string) => {
      const stream = {
        id: `assistant-stream-${idSuffix}`,
        role: 'assistant' as const,
        pending: true,
        parts: [
          {
            type: 'tool-call' as const,
            toolCallId: 'call_0',
            toolName: 'terminal',
            args: { cmd: 'pwd' },
            argsText: '{"cmd":"pwd"}'
          }
        ]
      }
      const initial = {
        ...createClientSessionState(`stored-${idSuffix}`, [
          { id: `user-sub-${idSuffix}`, role: 'user', parts: [textPart('check directory')] },
          stream
        ]),
        busy: true,
        streamId: stream.id
      }
      const states = { current: new Map<string, ClientSessionState>([[`rt-${idSuffix}`, initial]]) }
      const update = vi.fn((_id: string, updater: (state: ClientSessionState) => ClientSessionState) => {
        const next = updater(states.current.get(_id)!)
        states.current.set(_id, next)

        return next
      })
      vi.mocked(getLatestSessionMessages).mockResolvedValueOnce({
        session_id: `stored-${idSuffix}`,
        messages: [
          {
            id: 200,
            role: 'assistant',
            content: '',
            timestamp: 200,
            tool_calls: [{ id: 'call_0', type: 'function', function: { name: 'terminal', arguments: storedArgs } }]
          },
          { id: 201, role: 'tool', content: 'ls-out', tool_call_id: 'call_0', tool_name: 'terminal', timestamp: 201 }
        ],
        pagination: { limit: 120, offset: 0, order: 'latest', returned: 2, has_more: false }
      } as never)
      vi.mocked(getOlderSessionMessages).mockResolvedValue({ session_id: `stored-${idSuffix}`, messages: [] } as never)
      renderTile(vi.fn(), {
        runtimeIdByStoredSessionIdRef: { current: new Map([[`stored-${idSuffix}`, `rt-${idSuffix}`]]) },
        sessionStateByRuntimeIdRef: states,
        updateSessionState: update
      })
      await sessionTileDelegate()!.resumeTile(`stored-${idSuffix}`, { refreshTranscript: true })
      vi.mocked(getOlderSessionMessages).mockReset()

      return states.current.get(`rt-${idSuffix}`)!.messages
    }

    const mismatched = await runTruncated('arg-mismatch', '{"cmd":"ls"}')
    expect(mismatched.some(message => message.id === 'user-sub-arg-mismatch')).toBe(true)
    const assistants = mismatched.filter(message => message.role === 'assistant')
    expect(assistants).toHaveLength(2)
    expect(assistants[0].parts[0]).toMatchObject({ toolCallId: 'call_0', args: { cmd: 'ls' }, result: 'ls-out' })
    expect(assistants[1].id).toBe('assistant-stream-arg-mismatch')
    expect(assistants[1].parts[0]).toMatchObject({ toolCallId: 'call_0', args: { cmd: 'pwd' } })
    expect('result' in assistants[1].parts[0] ? assistants[1].parts[0].result : undefined).toBeUndefined()

    const missingArgs = await runTruncated('arg-missing', '{}')
    expect(missingArgs.map(message => message.id)).toEqual(['assistant-stream-arg-missing'])
    expect(missingArgs[0].parts[0]).toMatchObject({ toolCallId: 'call_0', args: { cmd: 'pwd' }, result: 'ls-out' })
  })

  it('keeps an earlier conflicting submission unanswered call_0 settled when resuming a tile with a waiting stream (A4)', async () => {
    const stream = {
      id: 'assistant-stream-new',
      role: 'assistant' as const,
      pending: true,
      parts: [{ type: 'tool-call' as const, toolCallId: 'call_0', toolName: 'terminal', args: {}, argsText: '{}' }]
    }
    const initial = {
      ...createClientSessionState('stored-wait-conflict', [
        { id: 'user-new-sub', role: 'user', parts: [textPart('run the release checks')] },
        stream
      ]),
      busy: true,
      streamId: stream.id
    }
    const states = { current: new Map<string, ClientSessionState>([['rt-wait-conflict', initial]]) }
    const update = vi.fn((_id: string, updater: (state: ClientSessionState) => ClientSessionState) => {
      const next = updater(states.current.get(_id)!)
      states.current.set(_id, next)

      return next
    })
    vi.mocked(getLatestSessionMessages).mockResolvedValueOnce({
      session_id: 'stored-wait-conflict',
      messages: [
        {
          id: 1,
          role: 'user',
          content: 'run the release checks',
          timestamp: 1,
          display_metadata: { submission_id: 'old-sub' }
        },
        {
          id: 2,
          role: 'assistant',
          content: '',
          timestamp: 2,
          tool_calls: [{ id: 'call_0', type: 'function', function: { name: 'terminal', arguments: '{}' } }]
        }
      ]
    } as never)

    renderTile(vi.fn(), {
      runtimeIdByStoredSessionIdRef: { current: new Map([['stored-wait-conflict', 'rt-wait-conflict']]) },
      sessionStateByRuntimeIdRef: states,
      updateSessionState: update
    })
    await sessionTileDelegate()!.resumeTile('stored-wait-conflict', { refreshTranscript: true })

    const refreshed = states.current.get('rt-wait-conflict')!
    const assistants = refreshed.messages.filter(message => message.role === 'assistant')
    expect(assistants).toHaveLength(2)
    expect(assistants[0].id).not.toBe(stream.id)
    expect(assistants[0].pending).not.toBe(true)
    expect(assistants[1].id).toBe(stream.id)
    expect(assistants[1].pending).toBe(true)
  })
})
