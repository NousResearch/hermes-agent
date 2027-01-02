import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { MessageReaction } from '@/types/hermes'

const reactionTestState = vi.hoisted(() => {
  const store = <T>(initial: T) => {
    let value = initial

    return {
      get: () => value,
      set: (next: T | ((current: T) => T)) => {
        value = typeof next === 'function' ? (next as (current: T) => T)(value) : next
      }
    }
  }

  const gateway = { request: vi.fn(async (..._args: any[]) => ({ row_id: 7, reactions: [] })) }

  return {
    activeSessionId: store<string | null>(null),
    gateway,
    gatewayStore: store(gateway),
    messages: store<any[]>([]),
    requestForOwnedSession: vi.fn(
      async <T>(
        _sessionId: string | null,
        request: typeof gateway.request,
        method: string,
        params: Record<string, unknown>
      ) => request(method, params) as Promise<T>
    ),
    selectedStoredSessionId: store<string | null>(null)
  }
})

vi.mock('@/store/gateway', () => ({ $gateway: reactionTestState.gatewayStore }))
vi.mock('@/store/notifications', () => ({ notifyError: vi.fn() }))
vi.mock('@/store/session-states', () => ({ requestForOwnedSession: reactionTestState.requestForOwnedSession }))
vi.mock('@/store/session', () => ({
  $activeSessionId: reactionTestState.activeSessionId,
  $messages: reactionTestState.messages,
  $selectedStoredSessionId: reactionTestState.selectedStoredSessionId,
  setMessages: (update: (messages: any[]) => any[]) =>
    reactionTestState.messages.set(update(reactionTestState.messages.get()))
}))

import { applyReaction, toggleMessageReaction } from '@/store/reactions'
const at = 1_700_000_000

beforeEach(() => {
  reactionTestState.activeSessionId.set(null)
  reactionTestState.selectedStoredSessionId.set(null)
  reactionTestState.messages.set([])
  reactionTestState.gateway.request.mockClear()
  reactionTestState.requestForOwnedSession.mockClear()
})

function reaction(emoji: string, author: MessageReaction['author']): MessageReaction {
  return { emoji, author, at }
}

describe('applyReaction', () => {
  it('adds a reaction to an empty message', () => {
    expect(applyReaction(undefined, '❤️', 'user')).toMatchObject([{ emoji: '❤️', author: 'user' }])
  })

  it('replaces the same author’s existing reaction (one per author)', () => {
    const next = applyReaction([reaction('❤️', 'user')], '😂', 'user')

    expect(next).toHaveLength(1)
    expect(next[0].emoji).toBe('😂')
  })

  it('retracts when the live reaction is re-sent', () => {
    expect(applyReaction([reaction('👍', 'user')], '👍', 'user')).toEqual([])
  })

  it('clears on an explicit null', () => {
    expect(applyReaction([reaction('👍', 'user')], null, 'user')).toEqual([])
  })

  it('keeps authors independent', () => {
    const next = applyReaction([reaction('🔥', 'agent')], '❤️', 'user')

    expect(next.map(r => r.author).sort()).toEqual(['agent', 'user'])
  })

  it('retracting one author leaves the other intact', () => {
    const next = applyReaction([reaction('🔥', 'agent'), reaction('❤️', 'user')], null, 'user')

    expect(next).toMatchObject([{ emoji: '🔥', author: 'agent' }])
  })

  it('never mutates the input array', () => {
    const before = [reaction('❤️', 'user')]
    const snapshot = [...before]

    applyReaction(before, '😂', 'user')

    expect(before).toEqual(snapshot)
  })
})

describe('toggleMessageReaction session binding', () => {
  it('uses the selected stored session while its runtime id is unset', async () => {
    reactionTestState.selectedStoredSessionId.set('stored-session')

    await toggleMessageReaction({ id: 'message-1', role: 'assistant', parts: [] }, '❤️')

    expect(reactionTestState.requestForOwnedSession).toHaveBeenCalledWith(
      'stored-session',
      expect.any(Function),
      'message.react',
      expect.objectContaining({ session_id: 'stored-session', newest_role: 'assistant', emoji: '❤️' })
    )
    expect(reactionTestState.gateway.request).toHaveBeenCalledTimes(1)
  })

  it('keeps the id of a reply joined from several rows when its reaction lands on a later one', async () => {
    reactionTestState.selectedStoredSessionId.set('stored-session')
    reactionTestState.messages.set([{ id: 'message-1', parts: [], role: 'assistant', rowId: 2 }])

    await toggleMessageReaction({ id: 'message-1', parts: [], role: 'assistant', rowId: 7 }, '❤️')

    expect(reactionTestState.messages.get()[0]).toMatchObject({ reactionRowId: 7, rowId: 2 })
  })

  it.each([
    ['the first row', 2, 4],
    ['the last row', 4, 2]
  ])('keeps the reaction Hermes left on another row of a joined reply, the user one on %s', async (_name, row, other) => {
    const heart = reaction('❤️', 'user')
    const thumb = reaction('👍', 'agent')
    const rows: Record<number, MessageReaction[]> = { [other]: [thumb], [row]: [heart] }
    const reply = { id: 'message-1', parts: [], role: 'assistant' as const, rowId: 2 }
    reactionTestState.selectedStoredSessionId.set('stored-session')
    reactionTestState.messages.set([{ ...reply, reactionRowId: row, reactions: [heart, thumb] }])
    reactionTestState.gateway.request.mockImplementation(async (_method, { author, emoji, row_id }) => {
      rows[row_id] = applyReaction(rows[row_id], emoji, author)

      return { reactions: rows[row_id] as never[], row_id }
    })
    const shown = () => reactionTestState.messages.get()[0].reactions.map((r: MessageReaction) => r.emoji)

    await toggleMessageReaction({ ...reply, rowId: row }, '😂')
    expect(shown().sort()).toEqual(['😂', '👍'].sort())

    await toggleMessageReaction({ ...reply, rowId: row }, null)
    expect(shown()).toEqual(['👍'])
    expect(rows).toEqual({ [other]: [thumb], [row]: [] })
  })

  it('keeps an agent reaction arriving while a user toggle is pending on a joined reply', async () => {
    const reply = { id: 'm', role: 'assistant' as const, parts: [], rowId: 2, reactionRowId: 4 }
    const agent = reaction('👀', 'agent')
    const mine = reaction('👍', 'user')
    reactionTestState.activeSessionId.set('runtime')
    reactionTestState.messages.set([reply])
    reactionTestState.gateway.request.mockResolvedValueOnce({ row_id: 4, reactions: [mine] as never[] })
    const pending = toggleMessageReaction({ ...reply, rowId: 4 }, '👍')
    reactionTestState.messages.set([{ ...reply, reactions: [mine, agent] }])
    expect(await pending).toBe(true)
    expect(reactionTestState.messages.get()[0].reactions).toEqual([agent, mine])
  })

  it('still rejects a genuinely new draft with no session identity', async () => {
    await toggleMessageReaction({ id: 'message-1', role: 'assistant', parts: [] }, '❤️')

    expect(reactionTestState.requestForOwnedSession).not.toHaveBeenCalled()
    expect(reactionTestState.gateway.request).not.toHaveBeenCalled()
  })

  it('keeps the reaction another row of a folded reply holds, and says whether the write landed', async () => {
    const message = { id: 'm1', role: 'assistant' as const, parts: [], rowId: 2, reactionRowId: 2 }

    reactionTestState.activeSessionId.set('runtime')
    reactionTestState.messages.set([{ ...message, reactions: [reaction('👍', 'user'), reaction('👀', 'agent')] }])
    reactionTestState.gateway.request.mockResolvedValueOnce({ row_id: 2, reactions: [] })

    expect(await toggleMessageReaction(message, '👍')).toBe(true)
    expect(reactionTestState.messages.get()[0].reactions).toEqual([reaction('👀', 'agent')])

    reactionTestState.gateway.request.mockRejectedValueOnce(new Error('refused'))

    expect(await toggleMessageReaction(message, '👍')).toBe(false)
    expect(reactionTestState.messages.get()[0].reactions).toEqual([reaction('👀', 'agent')])
  })
})
