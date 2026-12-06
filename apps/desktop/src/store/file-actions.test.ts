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
      language: undefined,
      path: '/work/notes.md',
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
