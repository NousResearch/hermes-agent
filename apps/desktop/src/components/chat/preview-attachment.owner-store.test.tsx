// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PRIMARY_SESSION_VIEW, type SessionView, SessionViewProvider } from '@/app/chat/session-view'
import { PreviewAttachment } from '@/components/chat/preview-attachment'
import type { HermesConnection } from '@/global'
import { $previewTabs, dropPreviewTabsForProfile, openPreview, previewTabsFor, setPreviewScope } from '@/store/preview'
import {
  $connection,
  $selectedStoredSessionId,
  _resetSessionOwnerHintsForTests,
  setSessionOwnerHint
} from '@/store/session'

const previousDesktop = window.hermesDesktop

function makeLocalFileResult(path: string, previewKind: 'directory' | 'missing' | 'text' = 'text') {
  return {
    kind: 'file' as const,
    label: path.split('/').filter(Boolean).pop() || path,
    path,
    previewKind,
    source: `file://${path}`,
    url: `file://${path}`
  }
}

function cleanupStores() {
  setPreviewScope('default')
  dropPreviewTabsForProfile('default', false)
  dropPreviewTabsForProfile('remote-work', false)
  $connection.set(null)
  $selectedStoredSessionId.set(null)
  _resetSessionOwnerHintsForTests({ storage: true })
  window.localStorage.clear()
}

describe('PreviewAttachment real-store owner isolation (#166225)', () => {
  beforeEach(() => {
    cleanupStores()
    $connection.set({ connectionId: 'local', mode: 'local' } as HermesConnection)
    $selectedStoredSessionId.set('session-primary')
  })

  afterEach(() => {
    cleanup()
    window.hermesDesktop = previousDesktop
    cleanupStores()
  })

  it('skips local FS probing for a remote-owned tile when foreground is local and opens its tab in the rail on screen', async () => {
    openPreview(
      {
        kind: 'file',
        label: 'primary.md',
        path: '/local/primary.md',
        previewKind: 'text',
        source: '/local/primary.md',
        url: 'file:///local/primary.md'
      },
      'session-primary',
      'runtime-primary',
      'default',
      'local'
    )
    expect($previewTabs.get().map(tab => tab.target.label)).toEqual(['primary.md'])

    setSessionOwnerHint('session-remote', {
      connectionId: 'vps-1',
      mode: 'remote',
      profile: 'remote-work'
    })

    const normalizePreviewTarget = vi.fn(async (raw: string) => makeLocalFileResult(raw, 'missing'))
    window.hermesDesktop = {
      normalizePreviewTarget,
      openDir: vi.fn(),
      revealPath: vi.fn()
    } as never

    const remoteTileView: SessionView = {
      ...PRIMARY_SESSION_VIEW,
      $cwd: atom('/srv/repo'),
      $runtimeId: atom<string | null>('runtime-remote'),
      $storedId: atom<string | null>('session-remote'),
      $transcriptStoredId: atom<string | null>('session-remote'),
      kind: 'tile'
    }

    render(
      <SessionViewProvider value={remoteTileView}>
        <PreviewAttachment target="docs/quarter%20one.md" />
      </SessionViewProvider>
    )

    await act(async () => {
      await Promise.resolve()
    })

    expect(normalizePreviewTarget).not.toHaveBeenCalled()
    expect((await screen.findAllByRole('button')).map(button => button.textContent)).toEqual([
      'Download',
      'Open preview'
    ])

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Open preview' }))
    })

    expect(normalizePreviewTarget).not.toHaveBeenCalled()
    // The rail on screen follows the primary chat's profile, so the tile's tab
    // has to land there to be seen at all. Owner isolation is the session and
    // connection stamped on the tab, not a hidden bucket.
    const opened = $previewTabs.get().find(tab => tab.target.label !== 'primary.md')
    expect(opened?.sessionId).toBe('session-remote')
    expect(opened?.connectionId).toBe('vps-1')
    expect(opened?.target.path).toBe('/srv/repo/docs/quarter one.md')
    expect(previewTabsFor('session-primary').map(tab => tab.target.label)).toEqual(['primary.md'])
    expect(previewTabsFor('session-remote').map(tab => tab.target.path)).toEqual(['/srv/repo/docs/quarter one.md'])
  })

  it('still classifies a local-owned tile against local disk while foreground connection is remote', async () => {
    $connection.set({ connectionId: 'vps-1', mode: 'remote' } as HermesConnection)
    setSessionOwnerHint('session-local', {
      connectionId: 'local',
      mode: 'local',
      profile: 'default'
    })

    const normalizePreviewTarget = vi.fn(async (raw: string, baseDir?: string) =>
      makeLocalFileResult(`${baseDir}/${raw}`, 'text')
    )
    window.hermesDesktop = {
      normalizePreviewTarget,
      openDir: vi.fn(),
      revealPath: vi.fn()
    } as never

    const localTileView: SessionView = {
      ...PRIMARY_SESSION_VIEW,
      $cwd: atom('/local/repo'),
      $runtimeId: atom<string | null>('runtime-local'),
      $storedId: atom<string | null>('session-local'),
      $transcriptStoredId: atom<string | null>('session-local'),
      kind: 'tile'
    }

    render(
      <SessionViewProvider value={localTileView}>
        <PreviewAttachment target="docs/guide.md" />
      </SessionViewProvider>
    )

    await screen.findByRole('button', { name: 'Open containing folder' })
    expect(normalizePreviewTarget).toHaveBeenCalledWith('docs/guide.md', '/local/repo')
  })

  it('never stamps the foreground connection onto a real preview tab when the session owner is unknown', async () => {
    $connection.set({ connectionId: 'vps-fg', mode: 'remote' } as HermesConnection)
    $selectedStoredSessionId.set('session-unknown')
    window.hermesDesktop = undefined as never

    const unknownView: SessionView = {
      ...PRIMARY_SESSION_VIEW,
      $cwd: atom('/srv/unknown'),
      $runtimeId: atom<string | null>('runtime-unknown'),
      $storedId: atom<string | null>('session-unknown'),
      $transcriptStoredId: atom<string | null>('session-unknown'),
      kind: 'primary'
    }

    render(
      <SessionViewProvider value={unknownView}>
        <PreviewAttachment target="docs/guide.md" />
      </SessionViewProvider>
    )

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Open preview' }))
    })

    const tab = $previewTabs.get().find(item => item.sessionId === 'session-unknown')
    expect(tab).toBeDefined()
    expect(tab?.connectionId).toBeUndefined()
    expect(tab?.target.path).toBe('/srv/unknown/docs/guide.md')
  })
})
