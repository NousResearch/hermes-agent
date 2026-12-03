import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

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

vi.mock('@/hermes', async () => ({
  ...(await vi.importActual('@/hermes')),
  listAllProfileSessions: async () => ({
    sessions: [{ id: 'artifact-session', title: 'Fixture', profile: 'origin-profile' }]
  }),
  getSessionMessages
}))
afterEach(() => {
  cleanup()
  $connection.set(null)
  $shellChoice.set(null)
  vi.clearAllMocks()
  vi.unstubAllGlobals()
  window.localStorage.clear()
  _resetItemIndexForTests()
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
    render(
      <MemoryRouter initialEntries={[enabled ? '/?tab=file' : '/']}>
        <ArtifactsView />
      </MemoryRouter>
    )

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

      // In V2 (Library), Markdown files open in the inline preview first; "Open file" launches remotely.
      if (enabled && name.endsWith('.md')) {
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
      const links = screen.getAllByRole('link')
      expect(links.map(link => link.getAttribute('href'))).toEqual([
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

it('opens a Library URL from the URL column, not only from the underlined name', async () => {
  $shellChoice.set(true)
  getSessionMessages.mockResolvedValue({
    messages: [
      {
        role: 'assistant',
        timestamp: 1000,
        content: 'https://example.com/report.txt'
      }
    ],
    session_id: 'artifact-session'
  })

  render(
    <MemoryRouter initialEntries={['/?tab=link']}>
      <ArtifactsView />
    </MemoryRouter>
  )

  const links = await screen.findAllByRole('link')
  expect(links.map(link => link.getAttribute('href'))).toEqual([
    'https://example.com/report.txt',
    'https://example.com/report.txt'
  ])
  expect(links[1].textContent).toContain('example.com/report.txt')
})
