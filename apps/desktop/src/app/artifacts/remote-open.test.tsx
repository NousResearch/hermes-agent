import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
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

it.each([false, true])(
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

  render(
    <MemoryRouter initialEntries={['/']}>
      <ArtifactsView />
    </MemoryRouter></QueryClientProvider>
  )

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
