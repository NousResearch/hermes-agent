// @vitest-environment jsdom
import { atom } from 'nanostores'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $routeOverlayOpen } from '@/app/routes'
import { $pendingRuntimeByTab } from '@/store/preview-ownership'
import { $selectedStoredSessionId } from '@/store/session'

import { showPreviewTab } from './show-preview-tab'

const mocks = vi.hoisted(() => ({
  docked: null as unknown as { set: (tabs: { id: string }[]) => void },
  fresh: vi.fn(),
  open: vi.fn(),
  tab: {} as { id: string; pinned?: boolean; sessionId?: string }
}))

vi.mock('../../open-session', () => ({ openSession: mocks.open }))
vi.mock('@/store/profile', async original => ({ ...(await original<object>()), newSessionInAgent: mocks.fresh }))
vi.mock('@/store/preview', async original => {
  const docked = atom<{ id: string }[]>([])
  mocks.docked = docked

  return { ...(await original<object>()), $dockedVisiblePreviewTabs: docked, previewTabInAnyProfile: () => mocks.tab }
})

const navigate = vi.fn()

beforeEach(() => {
  vi.clearAllMocks()
  $selectedStoredSessionId.set('chat-b')
})

afterEach(() => {
  $selectedStoredSessionId.set(null)
  $routeOverlayOpen.set(false)
  $pendingRuntimeByTab.set(new Map())
})

it('shows a pinned page beside the chat on screen, and closes a full page over that chat', () => {
  mocks.tab = { id: 'url:pin', pinned: true, sessionId: 'chat-a' }
  mocks.docked.set([mocks.tab])

  showPreviewTab('url:pin', navigate)
  expect(navigate).not.toHaveBeenCalled()

  $routeOverlayOpen.set(true)
  showPreviewTab('url:pin', navigate)
  expect(navigate).toHaveBeenCalledExactlyOnceWith('/chat-b')
  expect(mocks.open).not.toHaveBeenCalled()
})

it("closes Settings also when the page's own chat is the one under it", () => {
  mocks.tab = { id: 'url:own', sessionId: 'chat-b' }
  mocks.docked.set([mocks.tab])
  $routeOverlayOpen.set(true)

  showPreviewTab('url:own', navigate)
  expect(navigate).toHaveBeenCalledExactlyOnceWith('/chat-b')
})

it('waits for the chat of a page that is still being created, unless the user moves on', () => {
  mocks.docked.set([])

  const click = () => {
    mocks.tab = { id: 'url:new' }
    $pendingRuntimeByTab.set(new Map([['url:new', 'runtime']]))
    showPreviewTab('url:new', navigate)
    mocks.tab = { id: 'url:new', sessionId: 'chat-new' }
  }

  click()
  expect(mocks.open).not.toHaveBeenCalled()
  $pendingRuntimeByTab.set(new Map())
  expect(mocks.open).toHaveBeenCalledExactlyOnceWith('chat-new', navigate, 'in-place', expect.anything())

  click()
  window.location.hash = '#/settings'
  $pendingRuntimeByTab.set(new Map())
  expect(mocks.open).toHaveBeenCalledOnce()
  expect(mocks.fresh).not.toHaveBeenCalled()
  window.location.hash = ''
})
