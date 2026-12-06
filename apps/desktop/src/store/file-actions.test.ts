// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $notifications, clearNotifications } from '@/store/notifications'
import { $previewTabs, openPreview } from '@/store/preview'
import { $connection } from '@/store/session'
import { $workspaceChangeTick } from '@/store/workspace-events'

import {
  $renamingPath,
  beginInlineRename,
  cancelInlineRename,
  downloadRemoteFile,
  executeFileRename,
  shouldOfferFileRename,
  shouldOfferLocalReveal,
  shouldOfferRemoteFileDownload
} from './file-actions'

describe('shouldOfferRemoteFileDownload', () => {
  it('is only for files on a remote backend', () => {
    expect(shouldOfferRemoteFileDownload(false, true)).toBe(true)
    expect(shouldOfferRemoteFileDownload(true, true)).toBe(false)
    expect(shouldOfferRemoteFileDownload(false, false)).toBe(false)
    expect(shouldOfferRemoteFileDownload(true, false)).toBe(false)
  })
})

describe('shouldOfferLocalReveal', () => {
  // The OS file manager can only show what is on this computer (#115167): the
  // focused row's backend decides; the primary's mode only when it is untagged.
  it.each([
    ['', false, true],
    ['', true, false],
    ['local', true, true],
    ['mini', false, false],
    [undefined, true, false]
  ])('connection %s with primaryRemote=%s -> %s', (connectionId, primaryRemote, expected) => {
    expect(shouldOfferLocalReveal(connectionId, primaryRemote)).toBe(expected)
  })
})

describe('downloadRemoteFile', () => {
  const saveGatewayFile = vi.fn()

  beforeEach(() => {
    clearNotifications()
    saveGatewayFile.mockReset()
    vi.stubGlobal('hermesDesktop', { saveGatewayFile })
  })

  afterEach(() => {
    clearNotifications()
    vi.unstubAllGlobals()
  })

  it('saves a remote gateway file through the native download bridge', async () => {
    saveGatewayFile.mockResolvedValue({ path: '/Users/me/Downloads/notes.md', saved: true })

    await downloadRemoteFile('/home/linux/project/notes.md')

    expect(saveGatewayFile).toHaveBeenCalledWith(expect.objectContaining({ path: '/home/linux/project/notes.md' }))
    expect($notifications.get()[0]?.message).toBe('Saved')
  })

  it('stays quiet when the save dialog is canceled', async () => {
    saveGatewayFile.mockResolvedValue({ canceled: true, saved: false })

    await downloadRemoteFile('/home/linux/project/notes.md')

    expect($notifications.get()).toEqual([])
  })

  it('toasts when the gateway download fails', async () => {
    vi.stubGlobal('hermesDesktop', {})

    await downloadRemoteFile('/home/linux/project/notes.md')

    expect($notifications.get()[0]?.kind).toBe('error')
    expect($notifications.get()[0]?.title).toBe('Download failed')
  })
})

describe('executeFileRename and inline rename lifecycle', () => {
  beforeEach(() => {
    $previewTabs.set([])
    $connection.set(null)
    cancelInlineRename()
  })

  afterEach(() => {
    $previewTabs.set([])
    $connection.set(null)
    cancelInlineRename()
    vi.unstubAllGlobals()
  })

  it('retargets open file and folder-descendant preview tabs and bumps workspaceChangeTick', async () => {
    const api = vi.fn(async ({ body }: { body?: { name?: string; path?: string } }) => ({
      ok: true,
      path: body?.path === '/work/notes.txt' ? '/work/notes.md' : '/work/docs-v2'
    }))
    vi.stubGlobal('hermesDesktop', { api })
    $connection.set({ connectionId: 'gw-1', mode: 'remote', profile: 'default' } as never)

    openPreview({
      kind: 'file',
      label: 'notes.txt',
      language: 'text',
      path: '/work/notes.txt',
      previewKind: 'text',
      source: '/work/notes.txt',
      url: 'file:///work/notes.txt'
    })
    openPreview({
      kind: 'file',
      label: 'guide.md',
      language: 'markdown',
      path: '/work/docs/guide.md',
      previewKind: 'text',
      source: '/work/docs/guide.md',
      url: 'file:///work/docs/guide.md'
    })

    const beforeTick = $workspaceChangeTick.get()
    await expect(executeFileRename('/work/notes.txt', 'notes.md')).resolves.toBe('/work/notes.md')

    expect($workspaceChangeTick.get()).toBeGreaterThan(beforeTick)
    const renamedFileTab = $previewTabs.get().find(tab => tab.target.path === '/work/notes.md')
    expect(renamedFileTab?.target).toMatchObject({
      label: 'notes.md',
      language: 'markdown',
      path: '/work/notes.md',
      previewKind: 'text',
      source: '/work/notes.md',
      url: 'file:///work/notes.md'
    })

    await expect(executeFileRename('/work/docs', 'docs-v2')).resolves.toBe('/work/docs-v2')
    const descendantTab = $previewTabs.get().find(tab => tab.target.path === '/work/docs-v2/guide.md')
    expect(descendantTab?.target).toMatchObject({
      label: 'guide.md',
      language: 'markdown',
      path: '/work/docs-v2/guide.md',
      source: '/work/docs-v2/guide.md',
      url: 'file:///work/docs-v2/guide.md'
    })
  })

  it('reclassifies previewKind and renderMode on extension change without disturbing unrelated gateways or POSIX backslash siblings', async () => {
    const { setPreviewDirty } = await import('./preview-edit')
    const { $sessions } = await import('./session')
    const { retargetPreviewTabsForRename } = await import('./preview')

    const api = vi.fn(async ({ body }: { body?: { name?: string; path?: string } }) => ({
      ok: true,
      path: body?.path === '/work/page.txt' ? '/work/page.html' : '/work/docs-v2'
    }))
    vi.stubGlobal('hermesDesktop', { api })

    $sessions.set([
      { connection_id: 'gw-a', id: 'sess-a', profile: 'default' } as never,
      { connection_id: 'gw-b', id: 'sess-b', profile: 'default' } as never
    ])
    $connection.set({ connectionId: 'gw-a', mode: 'remote', profile: 'default' } as never)

    // Gateway A open text tab, Gateway B same-path tab, and POSIX sibling containing a literal backslash.
    $previewTabs.set([
      {
        connectionId: 'gw-a',
        id: 'file:/work/page.txt',
        sessionId: 'sess-a',
        target: {
          kind: 'file',
          label: 'page.txt',
          language: 'text',
          path: '/work/page.txt',
          previewKind: 'text',
          renderMode: 'source',
          source: '/work/page.txt',
          url: 'file:///work/page.txt'
        }
      },
      {
        id: 'file:/work/page.txt#2',
        sessionId: 'sess-b',
        target: {
          kind: 'file',
          label: 'page.txt',
          language: 'text',
          path: '/work/page.txt',
          previewKind: 'text',
          source: '/work/page.txt',
          url: 'file:///work/page.txt'
        }
      },
      {
        connectionId: 'gw-a',
        id: 'file:/work/docs\\notes.txt',
        sessionId: 'sess-a',
        target: {
          kind: 'file',
          label: 'docs\\notes.txt',
          language: 'text',
          path: '/work/docs\\notes.txt',
          previewKind: 'text',
          source: '/work/docs\\notes.txt',
          url: 'file:///work/docs%5Cnotes.txt'
        }
      }
    ])

    await executeFileRename('/work/page.txt', 'page.html')
    const tabA = $previewTabs.get().find(tab => tab.id === 'file:/work/page.txt')
    const tabB = $previewTabs.get().find(tab => tab.id === 'file:/work/page.txt#2')
    expect(tabA?.target).toMatchObject({
      label: 'page.html',
      language: 'html',
      path: '/work/page.html',
      previewKind: 'html',
      renderMode: undefined,
      url: 'file:///work/page.html'
    })
    // Gateway B's same-path tab must remain untouched.
    expect(tabB?.target.path).toBe('/work/page.txt')

    // POSIX folder rename must not treat backslash as a path separator.
    await executeFileRename('/work/docs', 'docs-v2')
    const backslashSibling = $previewTabs.get().find(tab => tab.id === 'file:/work/docs\\notes.txt')
    expect(backslashSibling?.target.path).toBe('/work/docs\\notes.txt')

    // Dirty tab keeps renderMode: 'source' on extension change so the active editor stays mounted.
    $previewTabs.set([
      {
        connectionId: 'gw-a',
        id: 'file:/work/draft.txt',
        sessionId: 'sess-a',
        target: {
          kind: 'file',
          label: 'draft.txt',
          language: 'text',
          path: '/work/draft.txt',
          previewKind: 'text',
          source: '/work/draft.txt',
          url: 'file:///work/draft.txt'
        }
      }
    ])
    setPreviewDirty('file:///work/draft.txt', true)
    try {
      retargetPreviewTabsForRename('/work/draft.txt', '/work/draft.html', { connectionId: 'gw-a', profile: 'default' })
      expect($previewTabs.get()[0]?.target).toMatchObject({
        path: '/work/draft.html',
        previewKind: 'html',
        renderMode: 'source'
      })
    } finally {
      setPreviewDirty('file:///work/draft.txt', false)
      $sessions.set([])
    }
  })

  it('cancels active inline rename when switching connections or profiles', () => {
    $connection.set({ connectionId: 'gw-1', mode: 'remote', profile: 'default' } as never)
    beginInlineRename('/work/notes.txt')
    expect($renamingPath.get()).toBe('/work/notes.txt')

    $connection.set({ connectionId: 'gw-2', mode: 'remote', profile: 'default' } as never)
    expect($renamingPath.get()).toBeNull()
  })

  it('reflects server rename capability via shouldOfferFileRename', () => {
    expect(shouldOfferFileRename(true)).toBe(true)
    expect(shouldOfferFileRename(false)).toBe(false)
  })
})
