// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { readActivePreview } from '@/app/chat/right-rail/preview-reader'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $rightRailActiveTabId } from '@/store/layout'
import {
  $previewTabs,
  $visiblePreviewTabs,
  closeRightRail,
  openPreview,
  previewTabIdsVisibleTo
} from '@/store/preview'
import { askPageBeforeClose } from '@/store/preview-page-close'
import { noteRoomMemberSession, trackRoomView } from '@/store/room-views'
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
      normalizePreviewTarget: vi.fn(async (path: string, cwd: string) =>
        path.startsWith('https:')
          ? { kind: 'url', label: path, source: path, url: path }
          : {
              kind: 'file',
              label: path,
              path: `${cwd}/${path}`,
              previewKind: 'html',
              source: path,
              url: `file://${cwd}/${path}`
            }
      )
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

it("keeps a group-chat bot out of other chats' pinned pages, and other chats out of the bot's page", async () => {
  const mineUrl = 'https://mine.test/'
  const leave = trackRoomView('room-1', true)
  openPreview({ kind: 'url', label: 'Mine', source: mineUrl, url: mineUrl }, 'my-chat')
  $previewTabs.set($previewTabs.get().map(tab => ({ ...tab, pinned: true })))
  const [mine] = $previewTabs.get()

  // The bot runs as the user's own agent, so nothing but the group chat tells the two apart.
  const settle = async (params: Record<string, unknown>) => {
    const { respond } = ask({ profile: 'default', ...params })
    await vi.waitFor(() => expect(respond).toHaveBeenCalled())
  }

  await settle({ action: 'close', url: mineUrl })
  expect(await readActivePreview({}, 'member')).toBeNull()
  await settle({ action: 'open', url: 'https://bot.test/' })
  expect($previewTabs.get()[0]).toEqual(mine)
  expect($previewTabs.get().map(tab => tab.target.url)).toEqual([mineUrl, 'https://bot.test/'])

  // The bot's page shows beside the user's chat, but only the bot's own group chat can use it.
  const botPage = $previewTabs.get()[1].id
  noteRoomMemberSession('other-member', 'room-2', 'default', 'local')
  expect($visiblePreviewTabs.get().map(tab => tab.id)).toContain(botPage)
  expect((await readActivePreview({}, 'my-chat'))?.url).toBe(mineUrl)
  expect(previewTabIdsVisibleTo('my-chat')).toEqual([mine.id])
  expect(previewTabIdsVisibleTo('other-member')).toEqual([])
  expect(previewTabIdsVisibleTo('member')).toEqual([botPage])
  leave()
})

it.each([undefined, 'https://bot.test/'])('tells a group-chat bot when its page asked to stay (url: %s)', async url => {
  const leave = trackRoomView('room-1', false)
  const opened = ask({ action: 'open', url: 'https://bot.test/' })
  await vi.waitFor(() => expect(opened.respond).toHaveBeenCalled())
  const askers: boolean[] = []

  const stop = askPageBeforeClose($previewTabs.get()[0].id, ({ byAgent, settle }) => {
    askers.push(byAgent)
    settle(false)

    return true
  })

  const { respond } = ask({ action: 'close', url })
  await vi.waitFor(() => expect(respond).toHaveBeenCalled())
  expect(JSON.parse(respond.mock.lastCall![0].value)).toMatchObject({ success: false })
  expect(askers).toEqual([true])
  expect($previewTabs.get()).toHaveLength(1)
  stop()
  leave()
})

it("closes an ordinary chat's own page and says when it asked to stay, leaving pins to the user", async () => {
  const url = 'https://form.test/'
  openPreview({ kind: 'url', label: 'Form', source: url, url }, 'my-chat')
  const [form] = $previewTabs.get()
  const close = { action: 'close', room_id: '', session_id: 'my-chat' }
  const stop = askPageBeforeClose(form.id, ({ settle }) => (settle(false), true))

  const claim = ask({ ...close, action: 'claim' })
  await vi.waitFor(() => expect(claim.respond).toHaveBeenCalledWith({ value: 'reports' }))
  const held = ask(close)
  await vi.waitFor(() => expect(held.respond).toHaveBeenCalled())
  expect(JSON.parse(held.respond.mock.calls[0][0].value)).toMatchObject({ success: false })
  stop()

  $previewTabs.set([form, { ...form, id: 'url:pin', pinned: true }])
  const closed = ask(close)
  await vi.waitFor(() => expect(closed.respond).toHaveBeenCalledWith({ value: JSON.stringify({ success: true }) }))
  expect($previewTabs.get().map(tab => tab.id)).toEqual(['url:pin'])
})
