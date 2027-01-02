import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PRIMARY_SESSION_VIEW, SessionViewProvider } from '@/app/chat/session-view'
import { PreviewAttachment } from '@/components/chat/preview-attachment'
import type * as PreviewStore from '@/store/preview'

// #101683 regression coverage: the delivered-file card must branch on the
// target's LOCAL filesystem state — an existing directory opens natively with
// no Download and no broken preview, an existing local file reveals instead of
// re-downloading, a remote-backend file keeps the gateway-backed actions, and a
// missing path reports instead of fabricating a preview tab.

const { isDesktopFsRemoteMode, notifyError, openPreview } = vi.hoisted(() => ({
  isDesktopFsRemoteMode: vi.fn(() => false),
  notifyError: vi.fn(),
  openPreview: vi.fn()
}))

vi.mock('@/lib/desktop-fs', () => ({
  isDesktopFsRemoteMode,
  readDesktopDir: vi.fn(),
  readDesktopFileDataUrl: vi.fn(),
  readDesktopFileText: vi.fn()
}))

vi.mock('@/store/notifications', () => ({ notifyError }))

vi.mock('@/store/preview', async importOriginal => ({
  ...(await importOriginal<typeof PreviewStore>()),
  $previewTabSources: atom<string[]>([]),
  closePreviewForSource: vi.fn(),
  openPreview
}))

const revealLabel = /^(Show in Finder|Show in Explorer|Open containing folder)$/
const previousDesktop = window.hermesDesktop

function fileTarget(path: string, previewKind = 'text') {
  return {
    kind: 'file' as const,
    label: path.split('/').filter(Boolean).pop() || path,
    path,
    previewKind,
    source: `file://${path}`,
    url: `file://${path}`
  }
}

function mountDesktopStub(normalizePreviewTarget: (target: string, baseDir?: string) => unknown) {
  const openDir = vi.fn(async () => ({ ok: true }))
  const revealPath = vi.fn(async () => true)

  window.hermesDesktop = {
    normalizePreviewTarget: vi.fn(normalizePreviewTarget),
    openDir,
    revealPath
  } as never

  return { openDir, revealPath }
}

async function buttons() {
  return (await screen.findAllByRole('button')).map(button => button.textContent)
}

describe('PreviewAttachment local target classification (#101683)', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    isDesktopFsRemoteMode.mockReturnValue(false)
  })

  afterEach(() => {
    cleanup()
    window.hermesDesktop = previousDesktop
  })

  it('opens a Windows file:///C:/... directory link natively with no Download or preview action', async () => {
    const { openDir, revealPath } = mountDesktopStub(() => fileTarget('C:/Users/E/reports/historical', 'directory'))

    render(<PreviewAttachment target="file:///C:/Users/E/reports/historical" />)

    const open = await screen.findByRole('button', { name: 'Open containing folder' })
    expect(await buttons()).toEqual(['Open containing folder'])

    await act(async () => {
      fireEvent.click(open)
    })

    expect(openDir).toHaveBeenCalledWith('C:/Users/E/reports/historical')
    expect(revealPath).not.toHaveBeenCalled()
    expect(openPreview).not.toHaveBeenCalled()
  })

  it('reveals an existing local file in the file manager instead of offering Download', async () => {
    const { openDir, revealPath } = mountDesktopStub(() => fileTarget('/work/report.md'))

    render(<PreviewAttachment target="/work/report.md" />)

    await screen.findByRole('button', { name: revealLabel })
    expect(await buttons()).toEqual([expect.stringMatching(revealLabel), 'Open preview'])

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: revealLabel }))
    })

    expect(revealPath).toHaveBeenCalledWith('/work/report.md')
    expect(openDir).not.toHaveBeenCalled()
  })

  it('keeps both file actions for a delivered MIDI score and never plays network shares inline', async () => {
    const view = render(<PreviewAttachment target="/work/score.midi" />)
    expect(screen.getByRole('button', { name: 'Play MIDI' })).toBeTruthy()
    expect(await buttons()).toEqual(['Download', 'Open preview', ''])
    view.rerender(<PreviewAttachment target="//nas/share/score.mid" />)
    expect(await buttons()).toEqual(['Download', 'Open preview'])
  })

  it('keeps Download and the preview action for a remote-backend file', async () => {
    isDesktopFsRemoteMode.mockReturnValue(true)
    const { openDir, revealPath } = mountDesktopStub(() => fileTarget('/srv/report.md'))

    render(<PreviewAttachment target="/srv/report.md" />)

    expect(await buttons()).toEqual(['Download', 'Open preview'])

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Open preview' }))
    })

    // The remote path is not on this machine: no native folder action fires.
    expect(openDir).not.toHaveBeenCalled()
    expect(revealPath).not.toHaveBeenCalled()
  })

  it('shows a remote agent\'s file that it wrote on this computer, and opens it from here', async () => {
    isDesktopFsRemoteMode.mockReturnValue(true)
    const { revealPath } = mountDesktopStub(() => fileTarget('/home/me/report.md'))
    const openExternal = vi.fn()
    window.hermesDesktop!.openExternal = openExternal

    const parts = [
      { args: { device: 'user', path: '/home/me/report.md' }, result: {}, toolName: 'write_file', type: 'tool-call' }
    ]

    render(
      <SessionViewProvider value={{ ...PRIMARY_SESSION_VIEW, $messages: atom([{ parts }]) } as never}>
        <PreviewAttachment target="/home/me/report.md" />
      </SessionViewProvider>
    )

    fireEvent.click(await screen.findByRole('button', { name: revealLabel }))
    // Its gateway has no such file: neither Download nor the gateway-backed preview is offered.
    expect(await buttons()).toEqual([expect.stringMatching(revealLabel), 'Open'])
    await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Open' })))

    expect(revealPath).toHaveBeenCalledWith('/home/me/report.md')
    expect(openExternal).toHaveBeenCalledWith('/home/me/report.md')
    expect(openPreview).not.toHaveBeenCalled()
  })

  it('retries an unclassified relative path on a deliberate click', async () => {
    const target = fileTarget('//nas/share/notes.txt')
    mountDesktopStub(vi.fn().mockResolvedValueOnce(null).mockResolvedValue(target))
    await act(async () => {
      render(<PreviewAttachment target="notes.txt" />)
    })
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Open preview' }))
    })
    expect(openPreview).toHaveBeenCalledWith(expect.objectContaining({ path: target.path }))
  })

  it('opens a deferred share directory natively on click', async () => {
    const target = fileTarget('//nas/share/reports', 'directory')
    const { openDir } = mountDesktopStub(() => target)
    render(<PreviewAttachment target="file://nas/share/reports" />)
    expect(window.hermesDesktop?.normalizePreviewTarget).not.toHaveBeenCalled()
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Open preview' }))
    })
    expect(openDir).toHaveBeenCalledWith(target.path)
    expect(openPreview).not.toHaveBeenCalled()
  })

  it('reports a missing path instead of opening a broken preview tab', async () => {
    mountDesktopStub(() => fileTarget('/work/gone.md', 'missing'))

    render(<PreviewAttachment target="/work/gone.md" />)

    const preview = await screen.findByRole('button', { name: 'Preview unavailable' })

    await act(async () => {
      fireEvent.click(preview)
    })

    expect(notifyError).toHaveBeenCalled()
    expect(openPreview).not.toHaveBeenCalled()
  })
})
