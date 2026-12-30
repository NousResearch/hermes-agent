// @vitest-environment jsdom
import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { SimplifiedSessionList } from '@/app/chat/sidebar/simplified-session-list'
import { HOVER_DWELL_MS } from '@/app/chat/sidebar/use-hover-dwell'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import type { SessionInfo } from '@/types/hermes'

const { getLatestSessionMessages, route } = vi.hoisted(() => ({
  getLatestSessionMessages: vi.fn(async () => ({ messages: [] })),
  route: { open: true }
}))

vi.mock('@/hermes', async original => ({
  ...(await original<Record<string, unknown>>()),
  getLatestSessionMessages
}))
vi.mock('@/api/sessions', async original => ({
  ...(await original<Record<string, unknown>>()),
  clearLatestSessionMessagesPrefetch: vi.fn()
}))
vi.mock('@/store/gateway', async original => ({
  ...(await original<Record<string, unknown>>()),
  gatewayRouteState: () => ({ gateway: null, key: 'k', open: route.open })
}))

import { clearLatestSessionMessagesPrefetch } from '@/api/sessions'
import { notifySessionsChanged } from '@/store/live-sync'
import { setActiveSessionId, setSelectedStoredSessionId } from '@/store/session'

import { registerPreloadHost } from './session-preload'

const noop = () => {}
const bound = new Map<string, string>()
const refresh = vi.fn()

const chat = (id: string) =>
  ({ connection_id: 'local', id, last_active: 1_700_000_000, message_count: 2, profile: 'default', source: 'desktop', title: id }) as SessionInfo

const chats = Array.from({ length: 20 }, (_, index) => chat(`chat-${index}`))
let release = noop
let rows: HTMLElement[] = []

const hover = async (row: HTMLElement, ms: number, init: { buttons?: number; pointerType?: string } = {}) => {
  const pointer = { pointerType: 'mouse', ...init }
  fireEvent.pointerEnter(row, pointer)
  fireEvent.pointerMove(row, pointer)
  await act(async () => vi.advanceTimersByTimeAsync(ms))
  fireEvent.pointerLeave(row, pointer)
}

beforeEach(() => {
  vi.useFakeTimers()
  getLatestSessionMessages.mockClear()
  route.open = true
  bound.clear()
  release = registerPreloadHost({ bindings: { current: bound }, refresh })
  refresh.mockClear()
  vi.mocked(clearLatestSessionMessagesPrefetch).mockClear()
  const { container } = render(
    <MemoryRouter>
      <StableNavigateProvider>
        <RootTooltipProvider>
          <SimplifiedSessionList
            activeSessionId={null}
            ambiguousIds={new Set()}
            onArchiveSession={noop}
            onBranchSession={noop}
            onDeleteSession={noop}
            onResumeSession={noop}
            onUpdate={noop}
            pinnedIds={new Set()}
            sessions={chats}
          />
        </RootTooltipProvider>
      </StableNavigateProvider>
    </MemoryRouter>
  )
  rows = [...container.querySelectorAll<HTMLElement>('.portal-session-row')]
})

afterEach(() => {
  release()
  cleanup()
  setActiveSessionId(null)
  setSelectedStoredSessionId(null)
  Reflect.deleteProperty(navigator, 'connection')
  vi.useRealTimers()
})

describe('resting the mouse on a sidebar chat', () => {
  it('reads that chat once, and a sweep down the list reads nothing', async () => {
    expect(rows.length).toBeGreaterThan(5)

    for (const row of rows) {
      await hover(row, HOVER_DWELL_MS / 2)
    }

    expect(getLatestSessionMessages).not.toHaveBeenCalled()

    // A slow pass spends longer than the dwell on a row, but never rests there.
    fireEvent.pointerEnter(rows[2], { pointerType: 'mouse' })

    for (let y = 0; y <= 40; y += 8) {
      fireEvent.pointerMove(rows[2], { clientY: y, pointerType: 'mouse' })
      await act(async () => vi.advanceTimersByTimeAsync(HOVER_DWELL_MS / 2))
    }

    fireEvent.pointerLeave(rows[2], { pointerType: 'mouse' })
    expect(getLatestSessionMessages).not.toHaveBeenCalled()

    // A press before the dwell ends leaves the read to the click.
    fireEvent.pointerEnter(rows[4], { pointerType: 'mouse' })
    fireEvent.pointerMove(rows[4], { pointerType: 'mouse' })
    fireEvent.pointerDown(rows[4], { button: 0, pointerType: 'mouse' })
    await act(async () => vi.advanceTimersByTimeAsync(HOVER_DWELL_MS * 2))
    expect(getLatestSessionMessages).not.toHaveBeenCalled()

    await hover(rows[3], HOVER_DWELL_MS * 5)
    expect(getLatestSessionMessages).toHaveBeenCalledTimes(1)
    expect(getLatestSessionMessages).toHaveBeenCalledWith(
      'chat-3',
      { connectionId: 'local', profile: 'default' },
      { handoff: 'seed' }
    )
  })

  it('reads nothing by touch, mid-drag, for a chat in hand, on data saving, or where no socket is open', async () => {
    const dwell = HOVER_DWELL_MS * 2
    await hover(rows[0], dwell, { pointerType: 'touch' })
    await hover(rows[0], dwell, { buttons: 1 })

    bound.set('chat-0', 'runtime-0')
    await hover(rows[0], dwell)

    route.open = false
    await hover(rows[1], dwell)
    route.open = true

    Object.defineProperty(navigator, 'connection', { configurable: true, value: { saveData: true } })
    await hover(rows[1], dwell)
    expect(getLatestSessionMessages).not.toHaveBeenCalled()
  })

  it('never opens a chat on a page a later reply has outdated', async () => {
    let seq = 0

    const changed = (id: string) => {
      seq += 1
      act(() =>
        notifySessionsChanged({ changes: [{ profile: 'default', seq, session_ids: [id] }] }, { connectionId: 'local' })
      )
    }

    // Before the click: the page is forgotten, so the click reads afresh. Another chat's reply is no reason to.
    await hover(rows[3], HOVER_DWELL_MS * 2)
    changed('chat-7')
    expect(clearLatestSessionMessagesPrefetch).not.toHaveBeenCalled()
    changed('chat-3')
    expect(clearLatestSessionMessagesPrefetch).toHaveBeenCalledTimes(1)

    // While the chat opens: nothing listens yet, so it is refreshed once bound.
    await hover(rows[5], HOVER_DWELL_MS * 2)
    act(() => setSelectedStoredSessionId('chat-5'))
    changed('chat-5')
    expect(refresh).not.toHaveBeenCalled()
    act(() => setActiveSessionId('runtime-5'))
    await act(async () => vi.advanceTimersByTimeAsync(1))
    expect(refresh).toHaveBeenCalledTimes(1)
    expect(refresh).toHaveBeenCalledWith('chat-5', 'runtime-5', expect.objectContaining({ connectionId: 'local' }))
  })
})
