// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { OverviewPane } from '@/app/redesign/overview-pane'
import { I18nProvider } from '@/i18n'
import type * as DesktopFs from '@/lib/desktop-fs'
import { _resetLibraryItemsForTests } from '@/store/library-items'
import { $previewTabs, setPreviewScope } from '@/store/preview'
import { setSelectedStoredSessionId, setSessions } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import type { SessionInfo } from '@/types/hermes'

import { ChatItemsPane } from './chat-items-pane'

const getLibraryItems = vi.hoisted(() => vi.fn())
const remoteFiles = vi.hoisted(() => vi.fn(() => true))
const readHtml = vi.hoisted(() => vi.fn(async () => `data:text/html;base64,${btoa('<p>hi</p>')}`))

vi.mock('@/hermes', async () => ({
  ...(await vi.importActual('@/hermes')),
  getCronJobs: vi.fn(async () => [])
}))
vi.mock('@/api/library-items', () => ({ getLibraryItems }))
// The browser-hosted Webapp: files live on the gateway, not on this computer.
vi.mock('@/lib/desktop-fs', async original => ({
  ...(await original<typeof DesktopFs>()),
  isDesktopFsRemoteMode: remoteFiles,
  readDesktopFileDataUrl: readHtml
}))

beforeEach(() => {
  Element.prototype.scrollIntoView = vi.fn()
  $shellChoice.set(true)
  setSessions([
    { id: 'chat', title: 'Report', profile: 'default', last_active: 50, message_count: 1, started_at: 1 } as SessionInfo
  ])
  setSelectedStoredSessionId('chat')
  getLibraryItems.mockResolvedValue({
    items: [
      {
        kind: 'document',
        last_active: 1,
        message_id: 1,
        profile: 'default',
        session_id: 'chat',
        session_title: 'Report',
        timestamp: 1000,
        value: '/srv/report/index.html'
      }
    ]
  })
})

afterEach(() => {
  cleanup()
  $previewTabs.set([])
  setPreviewScope('default')
  readHtml.mockClear()
  remoteFiles.mockReturnValue(true)
  vi.unstubAllGlobals()
  $shellChoice.set(null)
  setSelectedStoredSessionId(null)
  setSessions([])
  window.localStorage.clear()
  _resetLibraryItemsForTests()
})

const panes = [
  ['the chat items list', <ChatItemsPane />],
  [
    'Overview',
    <I18nProvider configClient={null}>
      <OverviewPane />
    </I18nProvider>
  ]
] as const

it.each(panes)('opens an HTML file from %s with its contents, not a bare file:// address', async (_name, pane) => {
  render(<MemoryRouter>{pane}</MemoryRouter>)

  fireEvent.click(await screen.findByRole('button', { name: /index\.html/ }))

  await waitFor(() => expect($previewTabs.get()[0]?.target.dataUrl).toMatch(/^data:text\/html/))
})

it.each(panes)('does not open a late read from %s in a different profile', async (_name, pane) => {
  const pending = Promise.withResolvers<string>()
  readHtml.mockReturnValueOnce(pending.promise)
  render(<MemoryRouter>{pane}</MemoryRouter>)

  fireEvent.click(await screen.findByRole('button', { name: /index\.html/ }))
  await waitFor(() => expect(readHtml).toHaveBeenCalledOnce())
  act(() => setPreviewScope('ops'))
  await act(async () => pending.resolve(`data:text/html;base64,${btoa('<p>old profile</p>')}`))

  expect($previewTabs.get()).toHaveLength(0)
})

it('still opens the tab of a file deleted from this computer, so the click is answered', async () => {
  remoteFiles.mockReturnValue(false)
  vi.stubGlobal('hermesDesktop', { normalizePreviewTarget: async () => null })
  render(<MemoryRouter>{panes[1][1]}</MemoryRouter>)

  fireEvent.click(await screen.findByRole('button', { name: /index\.html/ }))

  await waitFor(() => expect($previewTabs.get()[0]?.target.path).toBe('/srv/report/index.html'))
})
