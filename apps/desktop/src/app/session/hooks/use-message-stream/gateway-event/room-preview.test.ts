// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { createClientSessionState } from '@/lib/chat-runtime'
import { $rightRailActiveTabId } from '@/store/layout'
import { $visiblePreviewTabs, closeRightRail, openPreview } from '@/store/preview'
import { trackRoomView } from '@/store/room-views'
import { setActiveSessionId, setSelectedStoredSessionId } from '@/store/session'

import type { ServerRequestContext } from './server-request-context'
import { handleServerRequest } from './server-requests'

const deps = {
  activeSessionIdRef: { current: 'my-chat' },
  sessionInterrupted: () => false,
  sessionStateByRuntimeIdRef: { current: new Map() },
  updateSessionState: (_sessionId, update) => update(createClientSessionState('my-chat')),
  upsertToolCall: () => undefined
} as ServerRequestContext['deps']

function ask(params: Record<string, unknown>) {
  const respond = vi.fn()
  const decline = vi.fn()

  handleServerRequest(
    {
      connectionId: 'local',
      decline,
      fail: vi.fn(),
      id: 'srq-1',
      method: 'preview.tab',
      params: { cwd: '/bot', profile: 'scout', room_id: 'room-1', session_id: 'member', ...params },
      profile: 'default',
      respond
    },
    deps,
    'my-chat'
  )

  return { decline, respond }
}

const paths = () => $visiblePreviewTabs.get().map(tab => tab.target.path)

beforeEach(() => {
  setActiveSessionId('my-chat')
  setSelectedStoredSessionId('my-chat')
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: {
      normalizePreviewTarget: vi.fn(async (path: string, cwd: string) => ({
        kind: 'file',
        label: path,
        path: `${cwd}/${path}`,
        previewKind: 'html',
        source: path,
        url: `file://${cwd}/${path}`
      }))
    }
  })
})

afterEach(() => {
  closeRightRail()
  setActiveSessionId(null)
  setSelectedStoredSessionId(null)
})

it('opens a group-chat bot page only in a window with that group chat open, and closes it again', async () => {
  const elsewhere = ask({ action: 'open', url: 'page.html' })
  expect(elsewhere.decline).toHaveBeenCalled()
  expect(elsewhere.respond).not.toHaveBeenCalled()

  const leave = trackRoomView('room-1', true)
  const { respond } = ask({ action: 'open', url: 'page.html' })
  await vi.waitFor(() => expect(respond).toHaveBeenCalledWith({ value: JSON.stringify({ success: true }) }))
  expect(paths()).toEqual(['/bot/page.html'])

  const closed = ask({ action: 'close' })
  await vi.waitFor(() => expect(closed.respond).toHaveBeenCalled())
  expect(paths()).toEqual([])
  leave()
})

it('leaves the page the user has in front alone while the group chat is a background tab', async () => {
  openPreview({ kind: 'file', label: 'mine', path: '/mine.md', source: '/mine.md', url: 'file:///mine.md' })
  const front = $rightRailActiveTabId.get()
  const leave = trackRoomView('room-1', false)

  const { respond } = ask({ action: 'open', url: 'page.html' })
  await vi.waitFor(() => expect(respond).toHaveBeenCalled())
  expect(paths()).toContain('/bot/page.html')
  expect($rightRailActiveTabId.get()).toBe(front)
  leave()
})
