import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { StoredSessionViewProvider } from '@/app/chat/session-view'
import { $previewTabs, closeRightRail, openPreview, type PreviewTarget, setPreviewTabPinned } from '@/store/preview'
import { $connection, $selectedStoredSessionId } from '@/store/session'

import { PreviewStatusRow } from './preview-row'

describe('PreviewStatusRow', () => {
  beforeEach(() => {
    $connection.set(null)
    closeRightRail()
  })

  afterEach(() => {
    cleanup()
    $connection.set(null)
    $selectedStoredSessionId.set(null)
    closeRightRail()
    vi.restoreAllMocks()
  })

  it('opens remote non-HTML file artifacts in the in-app preview instead of the local browser bridge', async () => {
    const remotePath = '/home/agent/report.pdf'
    const openPreviewInBrowser = vi.fn(async () => undefined)

    $connection.set({ mode: 'remote' } as never)
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: {
        api: vi.fn(async () => ({ binary: true, byteSize: 42, mimeType: 'application/pdf' })),
        normalizePreviewTarget: vi.fn(async () => ({
          kind: 'file',
          label: 'report.pdf',
          path: remotePath,
          previewKind: 'binary',
          source: remotePath,
          url: 'file:///home/agent/report.pdf'
        })),
        openPreviewInBrowser
      }
    })

    render(
      <PreviewStatusRow
        item={{ cwd: '/home/agent', id: remotePath, label: 'report.pdf', target: remotePath }}
        onDismiss={() => undefined}
      />
    )

    fireEvent.click(screen.getByText('report.pdf'))

    await waitFor(() => {
      expect($previewTabs.get()).toEqual([
        expect.objectContaining({ target: expect.objectContaining({ kind: 'file', path: remotePath }) })
      ])
    })
    expect(openPreviewInBrowser).not.toHaveBeenCalled()
  })

  it('keeps local file artifacts on the browser bridge', async () => {
    const localPath = '/Users/alice/report.pdf'
    const openPreviewInBrowser = vi.fn(async () => undefined)

    $connection.set({ mode: 'local' } as never)
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: {
        normalizePreviewTarget: vi.fn(async () => ({
          kind: 'file',
          label: 'report.pdf',
          path: localPath,
          previewKind: 'binary',
          source: localPath,
          url: 'file:///Users/alice/report.pdf'
        })),
        openPreviewInBrowser
      }
    })

    render(
      <PreviewStatusRow
        item={{ cwd: '/Users/alice', id: localPath, label: 'report.pdf', target: localPath }}
        onDismiss={() => undefined}
      />
    )

    fireEvent.click(screen.getByText('report.pdf'))

    await waitFor(() => {
      expect(openPreviewInBrowser).toHaveBeenCalledWith('file:///Users/alice/report.pdf')
    })
    expect($previewTabs.get()).toEqual([])
  })

  it('keeps remote HTML on the staged browser-open path, not the in-app pane', async () => {
    const remotePath = '/home/agent/index.html'
    const html = '<!doctype html><html><body>hi</body></html>'
    const dataUrl = `data:text/html;base64,${btoa(html)}`
    const openPreviewInBrowser = vi.fn(async () => undefined)
    const saveImageBuffer = vi.fn(async () => '/tmp/staged.html')

    $connection.set({ mode: 'remote' } as never)
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: {
        api: vi.fn(async () => dataUrl),
        normalizePreviewTarget: vi.fn(async () => ({
          kind: 'file',
          label: 'index.html',
          path: remotePath,
          previewKind: 'html',
          source: remotePath,
          url: 'file:///home/agent/index.html'
        })),
        openPreviewInBrowser,
        saveImageBuffer
      }
    })

    render(
      <PreviewStatusRow
        item={{ cwd: '/home/agent', id: remotePath, label: 'index.html', target: remotePath }}
        onDismiss={() => undefined}
      />
    )

    fireEvent.click(screen.getByText('index.html'))

    await waitFor(() => {
      expect(saveImageBuffer).toHaveBeenCalled()
      expect(openPreviewInBrowser).toHaveBeenCalledWith('file:///tmp/staged.html')
    })
    expect($previewTabs.get()).toEqual([])
  })

  it("reads and toggles only its own chat's tab, never another chat's pin of the same file", async () => {
    const path = '/work/shared/report.html'
    const target = { kind: 'file', label: 'report.html', path, previewKind: 'html', source: path, url: `file://${path}` }

    $connection.set({ mode: 'local' } as never)
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { normalizePreviewTarget: vi.fn(async () => target), openPreviewInBrowser: vi.fn(async () => undefined) }
    })

    $selectedStoredSessionId.set('sess-a')
    openPreview(target as PreviewTarget, 'sess-a')
    const aPin = $previewTabs.get()[0]!.id
    setPreviewTabPinned(aPin, true)
    $selectedStoredSessionId.set('sess-b')

    const row = (owner: string) => (
      <StoredSessionViewProvider storedSessionId={owner}>
        <PreviewStatusRow item={{ cwd: '/work/shared', id: path, label: owner, target: path }} onDismiss={() => {}} />
      </StoredSessionViewProvider>
    )

    render(row('sess-b'))
    // B has no tab of its own: ⌘-click opens one instead of "closing" A's pin.
    fireEvent.click(screen.getByText('sess-b'), { metaKey: true })

    await waitFor(() => expect($previewTabs.get()).toHaveLength(2))
    expect($previewTabs.get().find(tab => tab.id === aPin)).toMatchObject({ pinned: true, sessionId: 'sess-a' })
    const bTab = $previewTabs.get().find(tab => tab.id !== aPin)!
    expect(bTab.sessionId).toBe('sess-b')

    // A's row (rendered while B is focused) closes A's pin, not B's tab.
    cleanup()
    render(row('sess-a'))
    fireEvent.click(screen.getByText('sess-a'), { metaKey: true })

    await waitFor(() => expect($previewTabs.get().map(tab => tab.id)).toEqual([bTab.id]))
  })
})
