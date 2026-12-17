import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as ApiClient from '@/api/client'
import { StoredSessionViewProvider } from '@/app/chat/session-view'
import type { ClientSessionState } from '@/app/types'
import { PreviewAttachment } from '@/components/chat/preview-attachment'
import type * as PreviewStore from '@/store/preview'
import { setSelectedStoredSessionId } from '@/store/session'
import { $sessionStates } from '@/store/session-states'

// #101683 regression coverage: the delivered-file card must branch on the
// target's LOCAL filesystem state — an existing directory opens natively with
// no Download and no broken preview, an existing local file reveals instead of
// re-downloading, a remote-backend file keeps the gateway-backed actions, and a
// missing path reports instead of fabricating a preview tab.

const { isDesktopFsRemoteMode, notifyError, openPreview, sessionFileOwnerScope } = vi.hoisted(() => ({
  isDesktopFsRemoteMode: vi.fn(() => false),
  notifyError: vi.fn(),
  openPreview: vi.fn(),
  sessionFileOwnerScope: vi.fn<(id: string) => { connectionId?: string; profile: string } | null>(() => ({
    profile: 'default'
  }))
}))

vi.mock('@/api/client', async importOriginal => ({
  ...(await importOriginal<typeof ApiClient>()),
  sessionFileOwnerScope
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
  const saveGatewayFile = vi.fn(async () => ({ saved: true }))

  window.hermesDesktop = {
    normalizePreviewTarget: vi.fn(normalizePreviewTarget),
    openDir,
    revealPath,
    saveGatewayFile
  } as never

  return { openDir, revealPath, saveGatewayFile }
}

async function buttons() {
  return (await screen.findAllByRole('button')).map(button => button.textContent)
}

describe('PreviewAttachment local target classification (#101683)', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    isDesktopFsRemoteMode.mockReturnValue(false)
    sessionFileOwnerScope.mockReturnValue({ profile: 'default' })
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

  it('opens a POSIX directory link through the native folder action', async () => {
    const { openDir } = mountDesktopStub(() => fileTarget('/work/reports/historical', 'directory'))

    render(<PreviewAttachment target="/work/reports/historical" />)

    const open = await screen.findByRole('button', { name: 'Open containing folder' })

    await act(async () => {
      fireEvent.click(open)
    })

    expect(openDir).toHaveBeenCalledWith('/work/reports/historical')
    expect(openPreview).not.toHaveBeenCalled()
  })

  it('reveals an existing local file in the file manager instead of offering Download', async () => {
    const { openDir, revealPath } = mountDesktopStub(() => fileTarget('/work/report.md'))

    render(<PreviewAttachment target="/work/report.md" />)

    await screen.findByRole('button', { name: 'Open containing folder' })
    expect(await buttons()).toEqual(['Open containing folder', 'Open preview'])

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Open containing folder' }))
    })

    expect(revealPath).toHaveBeenCalledWith('/work/report.md')
    expect(openDir).not.toHaveBeenCalled()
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

  it('gives a delayed open to the chat the link lives in, not the one focused when it resolves', async () => {
    let release: (value: unknown) => void = () => undefined
    const { revealPath } = mountDesktopStub(() => fileTarget('/repo/b/src/app.ts'))
    $sessionStates.set({ 'rt-b': { cwd: '/repo/b', storedSessionId: 'chat-b' } as ClientSessionState })
    setSelectedStoredSessionId('chat-a')

    try {
      render(
        <StoredSessionViewProvider storedSessionId="chat-b">
          <PreviewAttachment target="src/app.ts" />
        </StoredSessionViewProvider>
      )
      await screen.findByRole('button', { name: 'Open containing folder' })
      expect(window.hermesDesktop!.normalizePreviewTarget).toHaveBeenCalledWith('src/app.ts', '/repo/b')

      vi.mocked(window.hermesDesktop!.normalizePreviewTarget!).mockImplementationOnce(
        () => new Promise(resolve => (release = resolve)) as never
      )
      fireEvent.click(screen.getByRole('button', { name: 'Open preview' }))
      // Focus moves to another chat while the open is in flight.
      setSelectedStoredSessionId('chat-c')

      await act(async () => {
        release(fileTarget('/repo/b/src/app.ts'))
      })

      expect(openPreview).toHaveBeenCalledTimes(1)
      expect(vi.mocked(openPreview).mock.calls[0]!.slice(1, 3)).toEqual(['chat-b', 'rt-b'])

      fireEvent.click(screen.getByRole('button', { name: 'Open containing folder' }))
      await act(async () => undefined)
      expect(revealPath).toHaveBeenCalledWith('/repo/b/src/app.ts')
    } finally {
      $sessionStates.set({})
      setSelectedStoredSessionId(null)
    }
  })

  it("never stats another connection's chat files on this disk and downloads from that connection", async () => {
    const { saveGatewayFile } = mountDesktopStub(() => fileTarget('/repo/b/src/app.ts'))
    sessionFileOwnerScope.mockReturnValue({ connectionId: 'homelab', profile: 'coder' })
    $sessionStates.set({ 'rt-b': { cwd: '/repo/b', storedSessionId: 'chat-b' } as ClientSessionState })

    try {
      render(
        <StoredSessionViewProvider storedSessionId="chat-b">
          <PreviewAttachment target="src/app.ts" />
        </StoredSessionViewProvider>
      )

      expect(await buttons()).toEqual(['Download', 'Open preview'])

      await act(async () => {
        fireEvent.click(screen.getByRole('button', { name: 'Download' }))
        fireEvent.click(screen.getByRole('button', { name: 'Open preview' }))
      })

      expect(window.hermesDesktop!.normalizePreviewTarget).not.toHaveBeenCalled()
      expect(saveGatewayFile).toHaveBeenCalledWith(
        expect.objectContaining({ connectionId: 'homelab', profile: 'coder', sessionId: 'chat-b' })
      )
      expect(vi.mocked(openPreview).mock.calls[0]!.slice(0, 3)).toEqual([
        expect.objectContaining({ path: '/repo/b/src/app.ts' }),
        'chat-b',
        'rt-b'
      ])
    } finally {
      $sessionStates.set({})
    }
  })

  it("acts nowhere for a chat whose backend is unknown instead of using the window's", async () => {
    const { saveGatewayFile } = mountDesktopStub(() => fileTarget('/srv/report.md'))
    sessionFileOwnerScope.mockReturnValue(null)

    render(
      <StoredSessionViewProvider storedSessionId="chat-x">
        <PreviewAttachment target="/srv/report.md" />
      </StoredSessionViewProvider>
    )

    await act(async () => {
      fireEvent.click(await screen.findByRole('button', { name: 'Download' }))
      fireEvent.click(screen.getByRole('button', { name: 'Open preview' }))
    })

    expect(window.hermesDesktop!.normalizePreviewTarget).not.toHaveBeenCalled()
    expect(saveGatewayFile).not.toHaveBeenCalled()
    expect(openPreview).not.toHaveBeenCalled()
    expect(notifyError).toHaveBeenCalledTimes(2)
  })

  it("reports a relative path with no chat folder instead of resolving it against the app's", async () => {
    mountDesktopStub(() => fileTarget('/opt/app/src/app.ts'))

    render(<PreviewAttachment target="src/app.ts" />)

    const preview = await screen.findByRole('button', { name: 'Preview unavailable' })

    await act(async () => {
      fireEvent.click(preview)
    })

    expect(window.hermesDesktop!.normalizePreviewTarget).not.toHaveBeenCalled()
    expect(openPreview).not.toHaveBeenCalled()
    expect(notifyError).toHaveBeenCalled()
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
