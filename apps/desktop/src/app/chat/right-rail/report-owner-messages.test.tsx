import { act, cleanup, renderHook } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, describe, expect, it } from 'vitest'

import type { ChatMessage } from '@/lib/chat-messages/types'
import { $activeSessionId, $messages, $selectedStoredSessionId } from '@/store/session'
import type { SessionOwnerRoute } from '@/store/session-request-router'
import { $sessionStates, $sessionTiles } from '@/store/session-states'

import { ReportOwnerFollowsFocus, useOwnerMessages } from './report-owner-messages'

// Two gateways each hold a chat stored as `chat-1`: two different chats.
const GATEWAY_A: SessionOwnerRoute = { connectionId: 'gateway-a', profile: 'default' }
const GATEWAY_B: SessionOwnerRoute = { connectionId: 'gateway-b', profile: 'default' }

const turn = (id: string): ChatMessage =>
  ({ id, parts: [{ text: id, type: 'text' }], role: 'assistant' }) as ChatMessage
const onA = [turn('read on gateway A')]
const onB = [turn('read on gateway B')]

function runtime(owner: SessionOwnerRoute | undefined, messages: ChatMessage[], storedSessionId = 'chat-1') {
  return { messages, owner, storedSessionId }
}

/** The primary pane shows gateway A's `chat-1`; `others` are further runtimes. */
function primaryOnA(others: Record<string, unknown> = {}, primaryOwner: null | SessionOwnerRoute = GATEWAY_A) {
  $selectedStoredSessionId.set('chat-1')
  $activeSessionId.set('runtime-a')
  $sessionStates.set({ 'runtime-a': runtime(primaryOwner ?? undefined, onA), ...others } as never)
}

function owner(sessionId: string | undefined, route?: null | SessionOwnerRoute, pinned = false) {
  const wrapper = ({ children }: { children: ReactNode }) => (
    <ReportOwnerFollowsFocus.Provider value={pinned}>{children}</ReportOwnerFollowsFocus.Provider>
  )

  return renderHook(({ id, r }) => useOwnerMessages(id, r), { initialProps: { id: sessionId, r: route }, wrapper })
}

afterEach(() => {
  cleanup()
  $messages.set([])
  $sessionStates.set({})
  $sessionTiles.set([])
  $selectedStoredSessionId.set(null)
  $activeSessionId.set(null)
})

describe('useOwnerMessages with one stored id on two backends', () => {
  it('reads the primary chat when it is the only chat with that id (control)', () => {
    primaryOnA()

    expect(owner('chat-1').result.current?.messages).toBe(onA)
    expect(owner('chat-1', GATEWAY_A).result.current?.messages).toBe(onA)
  })

  it('claims nothing without the tab’s route while both backends hold the id', () => {
    primaryOnA({ 'runtime-b': runtime(GATEWAY_B, onB) })

    expect(owner('chat-1').result.current).toBeNull()
  })

  it('reads exactly the tab’s backend when given its route', () => {
    primaryOnA({ 'runtime-b': runtime(GATEWAY_B, onB) })

    expect(owner('chat-1', GATEWAY_B).result.current?.messages).toBe(onB)
    expect(owner('chat-1', GATEWAY_A).result.current?.messages).toBe(onA)
  })

  it('never reads another backend’s chat for a routed tab whose chat is not loaded', () => {
    primaryOnA()

    expect(owner('chat-1', GATEWAY_B).result.current).toBeNull()
  })

  it('does not let an unknown owner satisfy a route', () => {
    primaryOnA({}, null)

    expect(owner('chat-1', GATEWAY_A).result.current).toBeNull()
    // Without a route, a lone unknown-owner chat is still read, as before.
    expect(owner('chat-1').result.current?.messages).toBe(onA)
  })

  it('applies the route to a chat outside the primary pane too', () => {
    $selectedStoredSessionId.set('elsewhere')
    $activeSessionId.set('runtime-p')
    $sessionStates.set({
      'runtime-a': runtime(GATEWAY_A, onA),
      'runtime-b': runtime(GATEWAY_B, onB),
      'runtime-p': runtime(GATEWAY_A, [turn('primary')], 'elsewhere')
    } as never)

    expect(owner('chat-1').result.current).toBeNull()
    expect(owner('chat-1', GATEWAY_B).result.current?.messages).toBe(onB)
    expect(owner('chat-1', GATEWAY_A).result.current?.messages).toBe(onA)
  })

  it('reads nothing for a tab that recorded no owner route (null), loaded chats or not', () => {
    primaryOnA()
    expect(owner('chat-1', null).result.current).toBeNull()

    primaryOnA({ 'runtime-b': runtime(GATEWAY_B, onB) })
    expect(owner('chat-1', null).result.current).toBeNull()
    // A pinned tab follows focus whatever its route.
    expect(owner('chat-1', null, true).result.current?.messages).toBe(onA)
  })

  it('keeps a pinned tab on the focused chat whatever its stored id', () => {
    primaryOnA({ 'runtime-b': runtime(GATEWAY_B, onB) })

    expect(owner('chat-1', GATEWAY_B, true).result.current?.messages).toBe(onA)
  })

  it('follows a second backend loading after mount, and a route arriving later', () => {
    primaryOnA()
    const hook = owner('chat-1')

    expect(hook.result.current?.messages).toBe(onA)

    act(() => $sessionStates.set({ ...$sessionStates.get(), 'runtime-b': runtime(GATEWAY_B, onB) } as never))
    expect(hook.result.current).toBeNull()

    hook.rerender({ id: 'chat-1', r: { ...GATEWAY_B } })
    expect(hook.result.current?.messages).toBe(onB)
  })
})
