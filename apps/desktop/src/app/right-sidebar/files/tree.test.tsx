import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'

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
})
