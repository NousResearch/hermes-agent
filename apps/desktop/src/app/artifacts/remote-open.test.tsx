import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { _resetLibraryItemsForTests } from '@/store/library-items'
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

const getLibraryItems = vi.hoisted(() => vi.fn())

vi.mock('@/api/library-items', () => ({ getLibraryItems }))
afterEach(() => {
  cleanup()
  $connection.set(null)
  $shellChoice.set(null)
  vi.clearAllMocks()
  vi.unstubAllGlobals()
  window.localStorage.clear()
  _resetLibraryItemsForTests()
})

it.each([false, true])(
  'keeps file paths and originating scope intact through remote opening (V2=%s)',
  async enabled => {
    $shellChoice.set(enabled)
    getLibraryItems.mockResolvedValue({
      items: paths.map(value => ({
        kind: 'document',
        last_active: 1,
        message_id: 1,
        profile: 'origin-profile',
        session_id: 'artifact-session',
        session_title: 'Fixture',
        timestamp: 1000,
        value
      }))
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
    // The redesign's All view shelves one row; its Documents tab lists every file.
    render(
      <MemoryRouter initialEntries={[enabled ? '/?tab=document' : '/']}>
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

      // In V2 (Library), Markdown and text files open in the inline preview first; "Open file" launches remotely.
      if (enabled) {
        fireEvent.click(await screen.findByRole('button', { name: 'Open file' }))
        fireEvent.click(screen.getByRole('button', { name: 'Documents' }))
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

    expect(openExternal).not.toHaveBeenCalled()
    expect(getLibraryItems).toHaveBeenCalledWith('remote-fixture')
  }
)
