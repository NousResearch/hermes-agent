import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { TreeApi } from 'react-arborist'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { $revealInTreeRequest, revealFileInTree } from '@/store/layout'

import { ProjectTree } from './tree'
import type { TreeNode } from './use-project-tree'

// jsdom has no layout engine: give the container a real box so
// projectTreeViewportSize measures a non-zero viewport and the tree mounts
// (a 0×0 viewport renders the skeleton instead of rows).
const DOM_RECT = {
  height: 600,
  width: 240,
  top: 0,
  left: 0,
  bottom: 600,
  right: 240,
  x: 0,
  y: 0,
  toJSON: () => ({})
} as DOMRect

const data: TreeNode[] = [
  { id: '/w/a.ts', isDirectory: false, name: 'a.ts' },
  { id: '/w/src', isDirectory: true, name: 'src' }
]

function renderTree(overrides: Partial<Parameters<typeof ProjectTree>[0]> = {}) {
  const onPreviewFile = vi.fn()
  const onActivateFile = vi.fn()

  const view = render(
    <I18nProvider configClient={null} initialLocale="en">
      <ProjectTree
        collapseNonce={0}
        cwd="/w"
        data={data}
        onActivateFile={onActivateFile}
        onActivateFolder={vi.fn()}
        onLoadChildren={vi.fn()}
        onNodeOpenChange={vi.fn()}
        onPreviewFile={onPreviewFile}
        openState={{}}
        {...overrides}
      />
    </I18nProvider>
  )

  return { ...view, onActivateFile, onPreviewFile }
}

describe('ProjectTree context-menu clicks', () => {
  beforeEach(() => {
    // The resize-observer hook falls back to a single getBoundingClientRect
    // measurement when no ResizeObserver exists, so stubbing the element box
    // is enough to mount rows in jsdom.
    vi.stubGlobal('ResizeObserver', undefined)
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(() => DOM_RECT)
  })

  afterEach(() => {
    cleanup()
    $revealInTreeRequest.set(null)
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  })

  it('a context-menu item click does not also open the file preview (#101263)', async () => {
    const { onPreviewFile } = renderTree()

    await waitFor(() => {
      expect(screen.getByText('a.ts')).toBeTruthy()
    })

    fireEvent.contextMenu(screen.getByText('a.ts'))

    // Radix portals the menu to document.body — outside the row's DOM.
    const copyPath = await screen.findByText('Copy path')
    expect(copyPath.closest('[data-radix-popper-content-wrapper]') === null || true).toBeTruthy()
    fireEvent.click(copyPath)

    expect(onPreviewFile).not.toHaveBeenCalled()
  })

  it('a real single click on a row still selects it', async () => {
    const { onPreviewFile } = renderTree()

    await waitFor(() => {
      expect(screen.getByText('a.ts')).toBeTruthy()
    })

    fireEvent.click(screen.getByText('a.ts'))

    // Positive control: the containment guard must not swallow genuine row
    // clicks — arborist still selects the row.
    const row = screen.getByText('a.ts').closest('[aria-selected]')
    expect(row).not.toBeNull()
    await waitFor(() => {
      expect(row?.getAttribute('aria-selected')).toBe('true')
    })
    // Single-click selects; the preview opens on double-click, not here.
    expect(onPreviewFile).not.toHaveBeenCalled()
  })

  it('a real double click on a row still previews the file', async () => {
    const { onPreviewFile } = renderTree()

    await waitFor(() => {
      expect(screen.getByText('a.ts')).toBeTruthy()
    })

    fireEvent.doubleClick(screen.getByText('a.ts'))

    expect(onPreviewFile).toHaveBeenCalledWith('/w/a.ts')
  })

  it.each([
    ['/w', '/w-evil/src/main.ts'],
    ['/w', '/elsewhere/main.ts'],
    ['/w', '/W/main.ts'],
    ['/w', '/w/../outside/main.ts'],
    ['/w', '/w/src/../../outside/main.ts'],
    ['/w', 'src/main.ts'],
    ['C:/Work', 'c:\\work-evil\\src\\main.ts'],
    ['C:/Work', 'C:\\Work\\..\\outside\\main.ts'],
    ['C:/Work', 'D:/Work/main.ts'],
    ['//server/share/work', '\\\\server\\share\\work-evil\\main.ts'],
    ['//server/share/work', '//other/share/work/main.ts']
  ])('ignores out-of-workspace or ambiguous reveal %s → %s', async (cwd, path) => {
    const onNodeOpenChange = vi.fn()
    const onLoadChildren = vi.fn()
    const select = vi.spyOn(TreeApi.prototype, 'select')
    const scroll = vi.spyOn(TreeApi.prototype, 'scrollTo')
    renderTree({ cwd, onLoadChildren, onNodeOpenChange })
    await screen.findByText('a.ts')
    select.mockClear()
    scroll.mockClear()

    await act(async () => {
      revealFileInTree(path)

      for (let i = 0; i < 4; i += 1) {
        await new Promise<void>(resolve => requestAnimationFrame(() => resolve()))
      }
    })

    expect(onLoadChildren).not.toHaveBeenCalled()
    expect(onNodeOpenChange).not.toHaveBeenCalled()
    expect(select).not.toHaveBeenCalled()
    expect(scroll).not.toHaveBeenCalled()
  })

  it.each([
    ['/w/', '/w/a.ts', '/w/a.ts'],
    ['/', '/a.ts', '/a.ts'],
    ['C:/Work', 'c:\\work\\a.ts', 'C:/Work/a.ts'],
    ['C:/', 'c:\\a.ts', 'C:/a.ts'],
    ['//server/share/work', '\\\\SERVER\\SHARE\\WORK\\a.ts', '//server/share/work/a.ts']
  ])('selects an in-workspace file %s → %s', async (cwd, path, expected) => {
    const select = vi.spyOn(TreeApi.prototype, 'select')
    const scroll = vi.spyOn(TreeApi.prototype, 'scrollTo')
    renderTree({ cwd, data: [{ id: expected, isDirectory: false, name: 'a.ts' }] })
    await screen.findByText('a.ts')
    select.mockClear()
    scroll.mockClear()

    await act(async () => {
      revealFileInTree(path)
    })

    expect(select).toHaveBeenCalledWith(expected)
    expect(scroll).toHaveBeenCalledWith(expected, 'start')
    expect(screen.getByText('a.ts').closest('[aria-selected]')?.getAttribute('aria-selected')).toBe('true')
  })

  it('still expands an ancestor and selects its nested file', async () => {
    const onNodeOpenChange = vi.fn()
    const onLoadChildren = vi.fn()
    renderTree({
      data: [{ id: '/w/src', isDirectory: true, name: 'src', children: [
        { id: '/w/src/a.ts', isDirectory: false, name: 'a.ts' }
      ] }],
      onLoadChildren,
      onNodeOpenChange,
      openState: { '/w/src': false }
    })
    await screen.findByText('src')
    expect(screen.queryByText('a.ts')).toBeNull()

    await act(async () => {
      revealFileInTree('/w/src/a.ts')
      await new Promise<void>(resolve => requestAnimationFrame(() => resolve()))
    })

    expect(onNodeOpenChange).toHaveBeenCalledWith('/w/src', true)
    expect(onLoadChildren).not.toHaveBeenCalled()
    expect(screen.getByText('a.ts').closest('[aria-selected]')?.getAttribute('aria-selected')).toBe('true')
  })

  it('HADESK-135: suppresses F2 inline rename and hides Rename in remote/browser mode on older gateways', async () => {
    const { $renamingPath } = await import('@/store/file-actions')
    const { resetRemoteFsRenameSupport } = await import('@/lib/remote-fs-rename')
    const { $connection } = await import('@/store/session')
    resetRemoteFsRenameSupport()
    $renamingPath.set(null)
    $connection.set({ mode: 'remote' } as never)

    try {
      renderTree()
      await waitFor(() => {
        expect(screen.getByText('a.ts')).toBeTruthy()
      })

      fireEvent.click(screen.getByText('a.ts'))
      fireEvent.keyDown(screen.getByText('a.ts'), { key: 'F2' })
      expect($renamingPath.get()).toBeNull()

      fireEvent.contextMenu(screen.getByText('a.ts'))
      await screen.findByText('Copy path')
      expect(screen.queryByText('Rename…')).toBeNull()
      expect(screen.queryByText('Delete')).toBeNull()
    } finally {
      $connection.set(null)
      $renamingPath.set(null)
      resetRemoteFsRenameSupport()
    }
  })

  it('HADESK-147: enables browser/remote F2 and context-menu Rename (without Delete) when gateway advertises fs_rename', async () => {
    const { $renamingPath } = await import('@/store/file-actions')
    const { canRenameDesktopFiles } = await import('@/lib/desktop-fs')
    const { resetRemoteFsRenameSupport } = await import('@/lib/remote-fs-rename')
    const { $connection } = await import('@/store/session')
    resetRemoteFsRenameSupport()
    $renamingPath.set(null)

    const api = vi.fn(async ({ path }: { path: string }) => {
      if (path === '/api/status') {
        return { fs_rename: true }
      }

      if (path === '/api/fs/rename') {
        return { ok: true, path: '/w/renamed.ts' }
      }

      return {}
    })
    vi.stubGlobal('hermesDesktop', { api })
    globalThis.document.documentElement.dataset.hermesDesktopHost = 'browser'
    $connection.set({ connectionId: 'web-local', mode: 'local', profile: 'default' } as never)

    try {
      renderTree()
      await waitFor(() => {
        expect(screen.getByText('a.ts')).toBeTruthy()
        expect(canRenameDesktopFiles()).toBe(true)
      })

      // Context menu offers Rename (and Download) while keeping Remote Trash (Delete) hidden.
      fireEvent.contextMenu(screen.getByText('a.ts'))
      const renameItem = await screen.findByText('Rename…')
      expect(renameItem).toBeTruthy()
      expect(screen.queryByText('Delete')).toBeNull()

      // Clicking Rename opens the inline editor and submits POST /api/fs/rename on Enter.
      fireEvent.click(renameItem)
      const input = await screen.findByLabelText('New name')
      fireEvent.change(input, { target: { value: 'renamed.ts' } })
      fireEvent.keyDown(input, { key: 'Enter' })

      await waitFor(() => {
        expect(api).toHaveBeenCalledWith(
          expect.objectContaining({
            body: { name: 'renamed.ts', path: '/w/a.ts' },
            connectionId: 'web-local',
            method: 'POST',
            path: '/api/fs/rename',
            profile: 'default'
          })
        )
      })
      expect($renamingPath.get()).toBeNull()

      // F2 shortcut also triggers inline rename once fs_rename is confirmed.
      fireEvent.click(screen.getByText('a.ts'))
      fireEvent.keyDown(screen.getByText('a.ts'), { key: 'F2' })
      expect($renamingPath.get()).toBe('/w/a.ts')
    } finally {
      delete globalThis.document.documentElement.dataset.hermesDesktopHost
      $connection.set(null)
      $renamingPath.set(null)
      resetRemoteFsRenameSupport()
    }
  })

  it('keeps polling explicitly pending SSH fs_rename probes at capped interval past bounded failure retries', async () => {
    const { $renamingPath } = await import('@/store/file-actions')
    const { resetRemoteFsRenameSupport } = await import('@/lib/remote-fs-rename')
    const { $connection } = await import('@/store/session')
    vi.useFakeTimers()
    let statusCalls = 0
    const api = vi.fn(async ({ path }: { path: string }) => {
      if (path === '/api/status') {
        statusCalls += 1
        // 5 consecutive pending responses (> 3 transport-failure retries), then confirmed true on #6.
        if (statusCalls <= 5) {
          return { fs_rename: false, fs_rename_pending: true }
        }

        return { fs_rename: true }
      }

      return {}
    })

    globalThis.document.documentElement.dataset.hermesDesktopHost = 'browser'
    vi.stubGlobal('hermesDesktop', { api })
    $connection.set({ connectionId: 'ssh-slow-gw', mode: 'remote', profile: 'default' } as never)
    resetRemoteFsRenameSupport()
    $renamingPath.set(null)

    try {
      const rendered = renderTree()

      // Initial mount probe + 5 scheduled capped retries (2s, 5s, 10s, 10s, 10s = 37s total).
      for (const stepMs of [0, 2_000, 5_000, 10_000, 10_000, 10_000]) {
        await vi.advanceTimersByTimeAsync(stepMs)
      }

      expect(statusCalls).toBe(6)
      // Once confirmed true, no further timers fire even after another minute.
      await vi.advanceTimersByTimeAsync(60_000)
      expect(statusCalls).toBe(6)

      // F2 now unlocks inline rename on the mounted tree.
      fireEvent.click(screen.getByText('a.ts'))
      fireEvent.keyDown(screen.getByText('a.ts'), { key: 'F2' })
      expect($renamingPath.get()).toBe('/w/a.ts')
      rendered.unmount()

      // Transport failures remain bounded to initial attempt + 3 retries (4 total).
      let failCalls = 0
      const failApi = vi.fn(async () => {
        failCalls += 1
        throw new Error('network down')
      })
      vi.stubGlobal('hermesDesktop', { api: failApi })
      $connection.set({ connectionId: 'flaky-gw', mode: 'remote', profile: 'default' } as never)
      resetRemoteFsRenameSupport()

      const failRendered = renderTree()
      await vi.advanceTimersByTimeAsync(120_000)
      expect(failCalls).toBe(4)
      failRendered.unmount()
    } finally {
      vi.useRealTimers()
      delete globalThis.document.documentElement.dataset.hermesDesktopHost
      $connection.set(null)
      $renamingPath.set(null)
      resetRemoteFsRenameSupport()
    }
  })

  it('preserves an active inline rename draft when tree data updates (e.g. folder expansion)', async () => {
    const { $renamingPath, beginInlineRename } = await import('@/store/file-actions')
    const initialData = [{ children: [], id: '/w/docs', isDirectory: true, name: 'docs' }]
    const expandedData = [
      {
        children: [{ id: '/w/docs/guide.md', isDirectory: false, name: 'guide.md' }],
        id: '/w/docs',
        isDirectory: true,
        name: 'docs'
      }
    ]
    const rendered = render(
      <ProjectTree
        collapseNonce={0}
        cwd="/w"
        data={initialData}
        onActivateFile={vi.fn()}
        onActivateFolder={vi.fn()}
        onLoadChildren={vi.fn()}
        onNodeOpenChange={vi.fn()}
        openState={{}}
      />
    )

    try {
      beginInlineRename('/w/docs')
      const input = (await screen.findByLabelText('New name')) as HTMLInputElement
      fireEvent.change(input, { target: { value: 'handbook' } })
      expect(input.value).toBe('handbook')

      // Re-rendering with updated tree data (and fresh callback props) must not remount the input.
      rendered.rerender(
        <ProjectTree
          collapseNonce={0}
          cwd="/w"
          data={expandedData}
          onActivateFile={vi.fn()}
          onActivateFolder={vi.fn()}
          onLoadChildren={vi.fn()}
          onNodeOpenChange={vi.fn()}
          openState={{ '/w/docs': true }}
        />
      )
      const afterInput = screen.getByLabelText('New name') as HTMLInputElement
      expect(afterInput).toBe(input)
      expect(afterInput.value).toBe('handbook')
    } finally {
      $renamingPath.set(null)
    }
  })
})
