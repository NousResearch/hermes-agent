import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { $alwaysExternalLinks } from '@/store/external-links'
import { _resetItemIndexForTests } from '@/store/item-index'
import { $connection } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { ArtifactsView } from './index'

const paths = vi.hoisted(() => [
  '~/.hermes/memories/USER.md',
  './report.md',
  '../parent.md',
  String.raw`~\home.txt`,
  String.raw`.\child.txt`,
  String.raw`..\ancestor.txt`,
  'file:///C:/output/drive.txt',
  'file://server/share/unc.txt',
  '/srv/absolute.txt'
])

const getSessionMessages = vi.hoisted(() => vi.fn())
const getHermesConfigRecord = vi.hoisted(() => vi.fn(async () => ({})))

vi.mock('@/hermes', async () => ({
  ...(await vi.importActual('@/hermes')),
  listAllProfileSessions: async () => ({
    sessions: [{ id: 'artifact-session', title: 'Fixture', profile: 'origin-profile' }]
  }),
  getSessionMessages,
  getHermesConfigRecord
}))
afterEach(() => {
  cleanup()
  $connection.set(null)
  $shellChoice.set(null)
  $alwaysExternalLinks.set(false)
  vi.clearAllMocks()
  vi.unstubAllGlobals()
  window.localStorage.clear()
  _resetItemIndexForTests()
})

const renderView = (route = '/') =>
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter initialEntries={[route]}>
        <ArtifactsView />
      </MemoryRouter>
    </QueryClientProvider>
  )

it('replays an in-flight scan with config that arrives before its transcript', async () => {
  $shellChoice.set(false)
  let resolveConfig!: (value: object) => void
  let resolveMessages!: (value: object) => void
  getHermesConfigRecord.mockImplementationOnce(
    () =>
      new Promise(resolve => {
        resolveConfig = resolve
      })
  )
  const page = {
    messages: [
      { role: 'assistant', timestamp: 1000, content: 'https://example.com/scratch/draft-notes MEDIA:/tmp/keep.txt' }
    ],
    session_id: 'artifact-session'
  }
  getSessionMessages.mockImplementationOnce(
    () =>
      new Promise(resolve => {
        resolveMessages = resolve
      })
  )
  getSessionMessages.mockResolvedValue(page)
  renderView()
  await waitFor(() => expect(getSessionMessages).toHaveBeenCalled())
  // '(' is malformed and must be skipped; the first rule hides the link.
  await act(async () => {
    resolveConfig({ desktop: { artifacts: { ignore: ['draft-notes', '('] } } })
  })
  await act(async () => {
    await new Promise(resolve => setTimeout(resolve, 50))
  })
  await act(async () => {
    resolveMessages(page)
  })
  await waitFor(() => expect(getSessionMessages).toHaveBeenCalledTimes(2))
  await screen.findByRole('button', { name: 'keep.txt' })
  await waitFor(() => expect(screen.queryByRole('link', { name: /draft-notes/ })).toBeNull())
})

it.each([false, true])(
  'keeps file paths and originating scope intact through remote opening (V2=%s)',
  async enabled => {
    $shellChoice.set(enabled)
    getSessionMessages.mockResolvedValue({
      messages: [
        {
          role: 'assistant',
          timestamp: 1000,
          content: paths.map(path => `MEDIA:${path}`).join(' ') + ' https://example.com/report.txt'
        }
      ],
      session_id: 'artifact-session'
    })
    const saveGatewayFile = vi.fn().mockResolvedValue({ saved: true })
    const openExternal = vi.fn()
    vi.stubGlobal('hermesDesktop', { saveGatewayFile, openExternal })
    $connection.set({
      isFullscreen: false,
      nativeOverlayWidth: 0,
      logs: [],
      windowButtonPosition: null,
      mode: 'remote',
      connectionId: 'remote-fixture',
      profile: 'writer',
      baseUrl: 'http://localhost',
      token: '',
      wsUrl: ''
    })
    // The redesign's All view shows a short table; its Files tab lists every file.
    renderView(enabled ? '/?tab=file' : '/')

    for (const name of [
      'USER.md',
      'report.md',
      'parent.md',
      'home.txt',
      'child.txt',
      'ancestor.txt',
      'drive.txt',
      'unc.txt',
      'absolute.txt'
    ]) {
      fireEvent.click(await screen.findByRole('button', { name }))

      // In V2 (Library), Markdown and text files open in the inline preview first; "Open file" launches remotely.
      if (enabled) {
        fireEvent.click(await screen.findByRole('button', { name: 'Open file' }))
        fireEvent.click(screen.getByRole('button', { name: 'Files' }))
      }
    }

    await waitFor(() => expect(saveGatewayFile).toHaveBeenCalledTimes(paths.length))
    expect(saveGatewayFile.mock.calls.map(([request]) => request)).toEqual(
      paths.map(path => ({
        connectionId: 'remote-fixture',
        profile: 'origin-profile',
        sessionId: 'artifact-session',
        path,
        suggestedName: path.split(/[\\/]/).pop()
      }))
    )

    if (!enabled) {
      // Classic renders the URL row's Name and Location cells as links.
      expect(screen.getAllByRole('link').map(link => link.getAttribute('href'))).toEqual([
        'https://example.com/report.txt',
        'https://example.com/report.txt'
      ])
    }

    expect(openExternal).not.toHaveBeenCalled()
    expect(getSessionMessages).toHaveBeenCalledWith('artifact-session', 'origin-profile', {
      includeCompacted: true,
      limit: expect.any(Number),
      offset: 0,
      order: 'oldest'
    })
  }
)

it('opens the Classic Library URL column link and leaves file paths inert', async () => {
  $shellChoice.set(false)
  // Force the OS-browser branch so the click's handoff is observable after one call.
  $alwaysExternalLinks.set(true)
  getSessionMessages.mockResolvedValue({
    messages: [
      {
        role: 'assistant',
        timestamp: 1000,
        content: paths.map(path => `MEDIA:${path}`).join(' ') + ' https://example.com/report.txt'
      }
    ],
    session_id: 'artifact-session'
  })
  const saveGatewayFile = vi.fn().mockResolvedValue({ saved: true })
  const openExternal = vi.fn()
  vi.stubGlobal('hermesDesktop', { saveGatewayFile, openExternal })
  $connection.set({
    isFullscreen: false,
    nativeOverlayWidth: 0,
    logs: [],
    windowButtonPosition: null,
    mode: 'remote',
    connectionId: 'remote-fixture',
    profile: 'writer',
    baseUrl: 'http://localhost',
    token: '',
    wsUrl: ''
  })

  renderView()

  const locationLink = await screen.findByRole('link', { name: 'example.com/report.txt' })
  expect(locationLink.getAttribute('href')).toBe('https://example.com/report.txt')

  // Only the URL row's Name and Location cells are links; every file path stays inert.
  expect(screen.getAllByRole('link').map(link => link.getAttribute('href'))).toEqual([
    'https://example.com/report.txt',
    'https://example.com/report.txt'
  ])
  expect(screen.queryByRole('link', { name: /absolute\.txt/ })).toBeNull()

  fireEvent.click(locationLink)

  expect(openExternal).toHaveBeenCalledWith('https://example.com/report.txt')
})
