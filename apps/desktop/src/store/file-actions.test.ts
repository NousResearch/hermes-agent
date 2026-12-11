// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $notifications, clearNotifications } from '@/store/notifications'
import { $previewTabs, openPreview, setPreviewScope } from '@/store/preview'
import { $connection } from '@/store/session'
import { $workspaceChangeTick } from '@/store/workspace-events'

import {
  $renamingPath,
  beginInlineRename,
  cancelInlineRename,
  downloadRemoteFile,
  executeFileRename,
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

  it('never offers it in a Webapp tab, whose `local` is the gateway serving the page', () => {
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'

    try {
      expect(shouldOfferLocalReveal('local', true)).toBe(false)
    } finally {
      delete window.document.documentElement.dataset.hermesDesktopHost
    }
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

    const nowSpy = vi.spyOn(Date, 'now').mockReturnValue(Date.now() + 10_000)
    try {
      const beforeTick = $workspaceChangeTick.get()
      await expect(executeFileRename('/work/notes.txt', 'notes.md')).resolves.toBe('/work/notes.md')

      expect($workspaceChangeTick.get()).toBeGreaterThan(beforeTick)
    } finally {
      nowSpy.mockRestore()
    }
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

  it('reclassifies previewKind and prepares remote HTML dataUrl without disturbing pooled gateways or POSIX backslash siblings', async () => {
    const { setPreviewDirty } = await import('./preview-edit')
    const { $sessions } = await import('./session')
    const { retargetPreviewTabsForRename } = await import('./preview')

    const htmlDataUrl = `data:text/html;base64,${btoa('<!doctype html><html><body><h1>Hello</h1></body></html>')}`
    let failHtmlRead = false
    const api = vi.fn(async ({ body, path }: { body?: { name?: string; path?: string }; path?: string }) => {
      if (path?.startsWith('/api/fs/read-data-url')) {
        if (failHtmlRead) {
          throw new Error('500: read failed')
        }

        return { dataUrl: htmlDataUrl }
      }

      return {
        ok: true,
        path:
          body?.path === '/work/page.txt'
            ? '/work/page.html'
            : body?.path === '/work/fallback.txt'
              ? '/work/fallback.html'
              : '/work/docs-v2'
      }
    })
    vi.stubGlobal('hermesDesktop', { api })

    $sessions.set([
      { connection_id: 'gw-a', id: 'sess-a', profile: 'default' } as never,
      { connection_id: 'gw-b', id: 'sess-b', profile: 'default' } as never
    ])
    $connection.set({ connectionId: 'gw-a', mode: 'remote', profile: 'default' } as never)

    // Background pooled session on Gateway B opens a file while Gateway A is foreground (A11).
    openPreview(
      {
        kind: 'file',
        label: 'page.txt',
        language: 'text',
        path: '/work/page.txt',
        previewKind: 'text',
        source: '/work/page.txt',
        url: 'file:///work/page.txt'
      },
      'sess-b'
    )
    const pooledTab = $previewTabs.get().find(tab => tab.sessionId === 'sess-b')
    expect(pooledTab?.connectionId).toBe('gw-b')

    // Background pooled runtime whose stored session id has not bound yet (owner = null, runtimeId = 'rt-b')
    // must NOT be stamped with foreground Gateway A — even when no active primary runtime exists (A11).
    const { $activeSessionId } = await import('./session')
    $activeSessionId.set(null)
    openPreview(
      {
        kind: 'file',
        label: 'page.txt',
        language: 'text',
        path: '/work/page.txt',
        previewKind: 'text',
        source: '/work/page.txt',
        url: 'file:///work/page.txt'
      },
      null,
      'rt-b',
      'default'
    )
    const pendingBgTab = $previewTabs.get().find(tab => tab.sessionId === undefined)
    expect(pendingBgTab?.connectionId).toBeUndefined()

    // Gateway A open text tab and POSIX sibling containing a literal backslash.
    $previewTabs.set([
      ...$previewTabs.get(),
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
    const tabB = $previewTabs.get().find(tab => tab.sessionId === 'sess-b')
    expect(tabA?.target).toMatchObject({
      dataUrl: htmlDataUrl,
      label: 'page.html',
      language: 'html',
      path: '/work/page.html',
      previewKind: 'html',
      renderMode: undefined,
      url: 'file:///work/page.html'
    })
    // Gateway B's background pooled tab and unresolved background runtime tab must remain untouched.
    expect(tabB?.target.path).toBe('/work/page.txt')
    expect($previewTabs.get().find(tab => tab.sessionId === undefined)?.target.path).toBe('/work/page.txt')

    // When remote HTML preparation fails, fall back cleanly to source mode instead of rendering file://.
    failHtmlRead = true
    $previewTabs.set([
      {
        connectionId: 'gw-a',
        id: 'file:/work/fallback.txt',
        sessionId: 'sess-a',
        target: {
          kind: 'file',
          label: 'fallback.txt',
          language: 'text',
          path: '/work/fallback.txt',
          previewKind: 'text',
          source: '/work/fallback.txt',
          url: 'file:///work/fallback.txt'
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
    await executeFileRename('/work/fallback.txt', 'fallback.html')
    expect($previewTabs.get().find(tab => tab.id === 'file:/work/fallback.txt')?.target).toMatchObject({
      dataUrl: undefined,
      path: '/work/fallback.html',
      previewKind: 'html',
      renderMode: 'source',
      transient: true
    })

    // POSIX folder rename must not treat backslash as a path separator.
    await executeFileRename('/work/docs', 'docs-v2')
    const backslashSibling = $previewTabs.get().find(tab => tab.id === 'file:/work/docs\\notes.txt')
    expect(backslashSibling?.target.path).toBe('/work/docs\\notes.txt')

    // Native filenames containing `#` or `?` must still reclassify by their true extension.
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
    const hashPending = retargetPreviewTabsForRename('/work/draft.txt', '/work/report#1.html', {
      connectionId: 'gw-a',
      profile: 'default',
      remote: true
    })
    expect(hashPending).toHaveLength(1)
    expect($previewTabs.get()[0]?.target).toMatchObject({
      label: 'report#1.html',
      language: 'html',
      path: '/work/report#1.html',
      previewKind: 'html'
    })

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
      const pending = retargetPreviewTabsForRename('/work/draft.txt', '/work/draft.html', {
        connectionId: 'gw-a',
        profile: 'default',
        remote: true
      })
      expect(pending).toEqual([])
      expect($previewTabs.get()[0]?.target).toMatchObject({
        path: '/work/draft.html',
        previewKind: 'html',
        renderMode: 'source',
        transient: true
      })
    } finally {
      setPreviewDirty('file:///work/draft.txt', false)
      $activeSessionId.set(null)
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

  it('retargets original profile and connection tabs when switching away while rename is in flight', async () => {
    const { captureDesktopFsOperationScope } = await import('@/lib/desktop-fs')
    let resolveProfileRename!: (value: { ok: boolean; path: string }) => void
    let resolveConnectionRename!: (value: { ok: boolean; path: string }) => void
    let htmlReadCalls = 0
    const api = vi.fn(({ body, path }: { body?: { path?: string }; path?: string }) => {
      if (path?.startsWith('/api/fs/read-data-url')) {
        htmlReadCalls += 1

        return Promise.resolve({ dataUrl: 'data:text/html;base64,PGgxPkJhZDwvaDE+' })
      }

      if (body?.path === '/srv/report.txt') {
        return new Promise<{ ok: boolean; path: string }>(resolve => {
          resolveProfileRename = resolve
        })
      }

      return new Promise<{ ok: boolean; path: string }>(resolve => {
        resolveConnectionRename = resolve
      })
    })
    vi.stubGlobal('hermesDesktop', { api })

    try {
      // Case 1: switch profile while rename is in flight (`work` -> `personal`).
      setPreviewScope('work')
      $previewTabs.set([])
      $connection.set({ connectionId: 'gw-a', mode: 'remote', profile: 'work' } as never)
      openPreview({
        kind: 'file',
        label: 'report.txt',
        language: 'text',
        path: '/srv/report.txt',
        previewKind: 'text',
        source: '/srv/report.txt',
        url: 'file:///srv/report.txt'
      })
      const workScope = captureDesktopFsOperationScope()
      const profileRenamePromise = executeFileRename('/srv/report.txt', 'report.html', workScope)

      // User switches to `personal` before the server answers.
      $connection.set({ connectionId: 'gw-a', mode: 'remote', profile: 'personal' } as never)
      setPreviewScope('personal')
      $previewTabs.set([
        {
          connectionId: 'gw-a',
          id: 'file:/srv/report.txt',
          target: {
            kind: 'file',
            label: 'report.txt',
            language: 'text',
            path: '/srv/report.txt',
            previewKind: 'text',
            source: '/srv/report.txt',
            url: 'file:///srv/report.txt'
          }
        }
      ])

      const nowSpy = vi.spyOn(Date, 'now').mockReturnValue(Date.now() + 20_000)
      try {
        const tickBefore = $workspaceChangeTick.get()
        resolveProfileRename({ ok: true, path: '/srv/report.html' })
        await expect(profileRenamePromise).resolves.toBe('/srv/report.html')

        // Foreground `personal` tab, workspace tick, and HTML dataUrl fetch must stay untouched.
        expect($workspaceChangeTick.get()).toBe(tickBefore)
        expect(htmlReadCalls).toBe(0)
        expect($previewTabs.get()[0]?.target.path).toBe('/srv/report.txt')
      } finally {
        nowSpy.mockRestore()
      }

      // Returning to `work` restores the renamed tab path (with safe transient source fallback for HTML).
      setPreviewScope('work')
      expect($previewTabs.get()[0]?.target).toMatchObject({
        label: 'report.html',
        path: '/srv/report.html',
        previewKind: 'html',
        renderMode: 'source',
        transient: true
      })

      // Case 2: switch connection on the same profile (`gw-a:default` -> `gw-b:default`) while rename is in flight.
      setPreviewScope('default')
      $previewTabs.set([])
      $connection.set({ connectionId: 'gw-a', mode: 'remote', profile: 'default' } as never)
      openPreview({
        kind: 'file',
        label: 'shared.txt',
        language: 'text',
        path: '/srv/shared.txt',
        previewKind: 'text',
        source: '/srv/shared.txt',
        url: 'file:///srv/shared.txt'
      })
      const gwAScope = captureDesktopFsOperationScope()
      const connRenamePromise = executeFileRename('/srv/shared.txt', 'renamed.txt', gwAScope)

      // Switch to `gw-b` (same profile `default`) with both a stamped `gw-b` tab and an unstamped foreground tab.
      $connection.set({ connectionId: 'gw-b', mode: 'remote', profile: 'default' } as never)
      $previewTabs.set([
        ...$previewTabs.get(),
        {
          connectionId: 'gw-b',
          id: 'file:/srv/shared.txt#b',
          target: {
            kind: 'file',
            label: 'shared.txt',
            language: 'text',
            path: '/srv/shared.txt',
            previewKind: 'text',
            source: '/srv/shared.txt',
            url: 'file:///srv/shared.txt'
          }
        },
        {
          id: 'file:/srv/shared.txt#unstamped',
          target: {
            kind: 'file',
            label: 'shared.txt',
            language: 'text',
            path: '/srv/shared.txt',
            previewKind: 'text',
            source: '/srv/shared.txt',
            url: 'file:///srv/shared.txt'
          }
        }
      ])

      const nowSpy2 = vi.spyOn(Date, 'now').mockReturnValue(Date.now() + 40_000)
      try {
        const tickBefore = $workspaceChangeTick.get()
        resolveConnectionRename({ ok: true, path: '/srv/renamed.txt' })
        await expect(connRenamePromise).resolves.toBe('/srv/renamed.txt')

        expect($workspaceChangeTick.get()).toBe(tickBefore)
      } finally {
        nowSpy2.mockRestore()
      }

      // Gateway A's tab updated; Gateway B's stamped and unstamped foreground tabs stayed untouched.
      expect($previewTabs.get().find(tab => tab.connectionId === 'gw-a')?.target.path).toBe('/srv/renamed.txt')
      expect($previewTabs.get().find(tab => tab.id === 'file:/srv/shared.txt#b')?.target.path).toBe('/srv/shared.txt')
      expect($previewTabs.get().find(tab => tab.id === 'file:/srv/shared.txt#unstamped')?.target.path).toBe(
        '/srv/shared.txt'
      )

      // Case 3 (A1): Primary connection with NO explicit `profile` switches preview scopes mid-flight.
      // Must retarget the original `work` bucket and leave `personal`'s same-path tab untouched.
      let resolveNoProfileRename!: (value: { ok: boolean; path: string }) => void
      api.mockImplementationOnce(
        () =>
          new Promise<{ ok: boolean; path: string }>(resolve => {
            resolveNoProfileRename = resolve
          })
      )
      setPreviewScope('work')
      $previewTabs.set([])
      $connection.set({ connectionId: 'gw-a', mode: 'remote' } as never)
      openPreview({
        kind: 'file',
        label: 'notes.txt',
        language: 'text',
        path: '/srv/notes.txt',
        previewKind: 'text',
        source: '/srv/notes.txt',
        url: 'file:///srv/notes.txt'
      })
      const noProfileRename = executeFileRename('/srv/notes.txt', 'notes-v2.txt')

      setPreviewScope('personal')
      $previewTabs.set([
        {
          connectionId: 'gw-a',
          id: 'file:/srv/notes.txt#personal',
          target: {
            kind: 'file',
            label: 'notes.txt',
            language: 'text',
            path: '/srv/notes.txt',
            previewKind: 'text',
            source: '/srv/notes.txt',
            url: 'file:///srv/notes.txt'
          }
        }
      ])
      resolveNoProfileRename({ ok: true, path: '/srv/notes-v2.txt' })
      await expect(noProfileRename).resolves.toBe('/srv/notes-v2.txt')

      expect($previewTabs.get()[0]?.target.path).toBe('/srv/notes.txt')
      setPreviewScope('work')
      expect($previewTabs.get()[0]?.target.path).toBe('/srv/notes-v2.txt')
    } finally {
      setPreviewScope('work')
      $previewTabs.set([])
      setPreviewScope('personal')
      $previewTabs.set([])
      setPreviewScope('default')
      $previewTabs.set([])
    }
  })

  it('isolates switched-away legacy tabs, preserves mid-rename children, and rejects stale queued renames', async () => {
    const api = vi.fn()
    vi.stubGlobal('hermesDesktop', { api })

    try {
      // Case 4 (A2 + A8): Legacy connection with NO `connectionId`:
      // (a) Flipping render mode (which replaces `tab.target`) while rename is pending still preserves
      //     the open tab's identity across a subsequent connection switch.
      // (b) Closing the legacy tab and opening the same path on another legacy connection (reusing the
      //     `file:${url}` tab id) mints a fresh identity so the new tab is NOT retargeted.
      const { setPreviewRenderMode } = await import('./preview')
      let resolveLegacyModeRename!: (value: { ok: boolean; path: string }) => void
      api.mockImplementationOnce(
        () =>
          new Promise<{ ok: boolean; path: string }>(resolve => {
            resolveLegacyModeRename = resolve
          })
      )
      setPreviewScope('default')
      $previewTabs.set([])
      $connection.set({ baseUrl: 'http://legacy-gw-1', mode: 'remote', profile: 'default' } as never)
      openPreview({
        kind: 'file',
        label: 'page.html',
        language: 'html',
        path: '/srv/page.html',
        previewKind: 'html',
        renderMode: 'preview',
        source: '/srv/page.html',
        url: 'file:///srv/page.html'
      })
      const legacyHtmlTabId = $previewTabs.get()[0]!.id
      const legacyModeRename = executeFileRename('/srv/page.html', 'page-v2.html')
      setPreviewRenderMode(legacyHtmlTabId, 'source')
      $connection.set({ baseUrl: 'http://legacy-gw-2', mode: 'remote', profile: 'default' } as never)
      resolveLegacyModeRename({ ok: true, path: '/srv/page-v2.html' })
      await expect(legacyModeRename).resolves.toBe('/srv/page-v2.html')
      expect($previewTabs.get()[0]?.target.path).toBe('/srv/page-v2.html')

      let resolveLegacyRename!: (value: { ok: boolean; path: string }) => void
      api.mockImplementationOnce(
        () =>
          new Promise<{ ok: boolean; path: string }>(resolve => {
            resolveLegacyRename = resolve
          })
      )
      $previewTabs.set([])
      $connection.set({ baseUrl: 'http://legacy-gw-1', mode: 'remote', profile: 'default' } as never)
      openPreview({
        kind: 'file',
        label: 'legacy.txt',
        language: 'text',
        path: '/srv/legacy.txt',
        previewKind: 'text',
        source: '/srv/legacy.txt',
        url: 'file:///srv/legacy.txt'
      })
      const legacyRename = executeFileRename('/srv/legacy.txt', 'legacy-v2.txt')

      // Close the origin legacy tab, switch to a second legacy connection without id, and open the
      // same path so `openPreview` reuses the exact same `file:file:///srv/legacy.txt` tab id.
      $previewTabs.set([])
      $connection.set({ baseUrl: 'http://legacy-gw-2', mode: 'remote', profile: 'default' } as never)
      openPreview({
        kind: 'file',
        label: 'legacy.txt',
        language: 'text',
        path: '/srv/legacy.txt',
        previewKind: 'text',
        source: '/srv/legacy.txt',
        url: 'file:///srv/legacy.txt'
      })
      resolveLegacyRename({ ok: true, path: '/srv/legacy-v2.txt' })
      await expect(legacyRename).resolves.toBe('/srv/legacy-v2.txt')

      expect($previewTabs.get()[0]?.target.path).toBe('/srv/legacy.txt')

      // (c) (A9) Switching from legacy gateway 1 to legacy gateway 2 and opening the same path
      //     WITHOUT closing gateway 1's tab reuses the slot but mints a fresh token, so gateway 1's
      //     pending rename must NOT retarget gateway 2's foreground file.
      let resolveLegacyReopenRename!: (value: { ok: boolean; path: string }) => void
      api.mockImplementationOnce(
        () =>
          new Promise<{ ok: boolean; path: string }>(resolve => {
            resolveLegacyReopenRename = resolve
          })
      )
      $previewTabs.set([])
      $connection.set({ baseUrl: 'http://legacy-gw-1', mode: 'remote', profile: 'default' } as never)
      openPreview({
        kind: 'file',
        label: 'shared-legacy.txt',
        language: 'text',
        path: '/srv/shared-legacy.txt',
        previewKind: 'text',
        source: '/srv/shared-legacy.txt',
        url: 'file:///srv/shared-legacy.txt'
      })
      const legacyReopenRename = executeFileRename('/srv/shared-legacy.txt', 'shared-legacy-v2.txt')

      // Do NOT clear `$previewTabs` — switch directly to legacy gateway 2 and reopen the same path.
      $connection.set({ baseUrl: 'http://legacy-gw-2', mode: 'remote', profile: 'default' } as never)
      openPreview({
        kind: 'file',
        label: 'shared-legacy.txt',
        language: 'text',
        path: '/srv/shared-legacy.txt',
        previewKind: 'text',
        source: '/srv/shared-legacy.txt',
        url: 'file:///srv/shared-legacy.txt'
      })
      resolveLegacyReopenRename({ ok: true, path: '/srv/shared-legacy-v2.txt' })
      await expect(legacyReopenRename).resolves.toBe('/srv/shared-legacy-v2.txt')
      expect($previewTabs.get()[0]?.target.path).toBe('/srv/shared-legacy.txt')

      // (d) (A11) A restored legacy tab (no origin symbol yet) reopened on the SAME legacy gateway
      //     before switching away must preserve its token and still retarget when rename finishes.
      let resolveRestoredRename!: (value: { ok: boolean; path: string }) => void
      api.mockImplementationOnce(
        () =>
          new Promise<{ ok: boolean; path: string }>(resolve => {
            resolveRestoredRename = resolve
          })
      )
      $connection.set({ baseUrl: 'http://legacy-gw-1', mode: 'remote', profile: 'default' } as never)
      $previewTabs.set([
        {
          id: 'file:/srv/restored.txt',
          target: {
            kind: 'file',
            label: 'restored.txt',
            language: 'text',
            path: '/srv/restored.txt',
            previewKind: 'text',
            source: '/srv/restored.txt',
            url: 'file:///srv/restored.txt'
          }
        }
      ])
      const restoredRename = executeFileRename('/srv/restored.txt', 'restored-v2.txt')
      // Reopen on the SAME legacy gateway before switching away to legacy gateway 2.
      openPreview({
        kind: 'file',
        label: 'restored.txt',
        language: 'text',
        path: '/srv/restored.txt',
        previewKind: 'text',
        source: '/srv/restored.txt',
        url: 'file:///srv/restored.txt'
      })
      $connection.set({ baseUrl: 'http://legacy-gw-2', mode: 'remote', profile: 'default' } as never)
      resolveRestoredRename({ ok: true, path: '/srv/restored-v2.txt' })
      await expect(restoredRename).resolves.toBe('/srv/restored-v2.txt')
      expect($previewTabs.get()[0]?.target.path).toBe('/srv/restored-v2.txt')

      // (e) (A12) If legacy gateway B's tab is already open in the bucket when legacy gateway A starts
      //     a rename, switching back to B before completion must NOT retarget B's tab.
      let resolveCrossLegacyRename!: (value: { ok: boolean; path: string }) => void
      api.mockImplementationOnce(
        () =>
          new Promise<{ ok: boolean; path: string }>(resolve => {
            resolveCrossLegacyRename = resolve
          })
      )
      $previewTabs.set([])
      $connection.set({ baseUrl: 'http://legacy-gw-2', mode: 'remote', profile: 'default' } as never)
      openPreview(
        {
          kind: 'file',
          label: 'b-only.txt',
          language: 'text',
          path: '/srv/b-only.txt',
          previewKind: 'text',
          source: '/srv/b-only.txt',
          url: 'file:///srv/b-only.txt'
        },
        'sess-legacy-b'
      )
      $connection.set({ baseUrl: 'http://legacy-gw-1', mode: 'remote', profile: 'default' } as never)
      const crossLegacyRename = executeFileRename('/srv/b-only.txt', 'b-only-v2.txt')
      $connection.set({ baseUrl: 'http://legacy-gw-2', mode: 'remote', profile: 'default' } as never)
      resolveCrossLegacyRename({ ok: true, path: '/srv/b-only-v2.txt' })
      await expect(crossLegacyRename).resolves.toBe('/srv/b-only-v2.txt')
      expect($previewTabs.get().find(tab => tab.sessionId === 'sess-legacy-b')?.target.path).toBe('/srv/b-only.txt')

      // Case 5 (A6): Folder rename starts on `gw-a`, user opens a child file on `gw-a` while the POST
      // is pending, then switches away to `gw-b` — the newly opened `gw-a` child tab must still retarget.
      let resolveFolderRename!: (value: { ok: boolean; path: string }) => void
      api.mockImplementationOnce(
        () =>
          new Promise<{ ok: boolean; path: string }>(resolve => {
            resolveFolderRename = resolve
          })
      )
      setPreviewScope('default')
      $previewTabs.set([])
      $connection.set({ connectionId: 'gw-a', mode: 'remote', profile: 'default' } as never)
      const folderRename = executeFileRename('/srv/folder', 'folder-v2')
      openPreview({
        kind: 'file',
        label: 'child.txt',
        language: 'text',
        path: '/srv/folder/child.txt',
        previewKind: 'text',
        source: '/srv/folder/child.txt',
        url: 'file:///srv/folder/child.txt'
      })
      $connection.set({ connectionId: 'gw-b', mode: 'remote', profile: 'default' } as never)
      resolveFolderRename({ ok: true, path: '/srv/folder-v2' })
      await expect(folderRename).resolves.toBe('/srv/folder-v2')
      expect($previewTabs.get().find(tab => tab.connectionId === 'gw-a')?.target.path).toBe('/srv/folder-v2/child.txt')

      // Case 6 (A5): Caller omitting `scope` queues behind a save lock and switches connections before
      // acquiring the lock — rename must reject instead of renaming on the newly active connection.
      const { desktopFsRequestRouteKey } = await import('@/lib/desktop-fs')
      const { withFileSaveLock } = await import('./file-actions')
      let releaseBlockingSave!: () => void
      $connection.set({ connectionId: 'gw-a', mode: 'remote', profile: 'default' } as never)
      const saveHold = withFileSaveLock(desktopFsRequestRouteKey(), '/srv/queued.txt', () => {
        return new Promise<void>(resolve => {
          releaseBlockingSave = resolve
        })
      })
      const queuedRename = executeFileRename('/srv/queued.txt', 'queued-v2.txt')
      const callsBeforeSwitch = api.mock.calls.length
      $connection.set({ connectionId: 'gw-b', mode: 'remote', profile: 'default' } as never)
      releaseBlockingSave()
      await saveHold
      await expect(queuedRename).rejects.toThrow('Workspace connection changed while renaming')
      expect(api.mock.calls.length).toBe(callsBeforeSwitch)
    } finally {
      setPreviewScope('work')
      $previewTabs.set([])
      setPreviewScope('personal')
      $previewTabs.set([])
      setPreviewScope('default')
      $previewTabs.set([])
    }
  })
})
