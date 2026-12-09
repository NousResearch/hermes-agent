import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { atom, type WritableAtom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PRIMARY_SESSION_VIEW, type SessionView, SessionViewProvider } from '@/app/chat/session-view'
import { PreviewAttachment } from '@/components/chat/preview-attachment'
import { $previewTabSources } from '@/store/preview'
import type * as PreviewStore from '@/store/preview'
import { $focusedSessionIsTile, $focusedStoredSessionId } from '@/store/session-focus'
import type * as SessionFocusStore from '@/store/session-focus'
import type * as SessionStatesStore from '@/store/session-states'

// #101683 regression coverage: the delivered-file card must branch on the
// target's LOCAL filesystem state — an existing directory opens natively with
// no Download and no broken preview, an existing local file reveals instead of
// re-downloading, a remote-backend file keeps the gateway-backed actions, and a
// missing path reports instead of fabricating a preview tab.

const {
  isDesktopFsRemoteMode,
  knownOwnerForSession,
  notifyError,
  openPreview,
  ownerConnectionMode,
  previewScopeForRuntime
} = vi.hoisted(() => ({
  isDesktopFsRemoteMode: vi.fn(() => false),
  knownOwnerForSession: vi.fn<(_id?: null | string) => unknown>(() => undefined),
  notifyError: vi.fn(),
  openPreview: vi.fn(),
  ownerConnectionMode: vi.fn<(_owner: unknown) => 'local' | 'remote' | null>(owner =>
    owner && typeof owner === 'object' && 'mode' in owner && (owner.mode === 'local' || owner.mode === 'remote')
      ? owner.mode
      : null
  ),
  previewScopeForRuntime: vi.fn<(_id?: string) => string>(() => 'default')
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

vi.mock('@/store/session-focus', async importOriginal => ({
  ...(await importOriginal<typeof SessionFocusStore>()),
  $focusedSessionIsTile: atom<boolean>(false),
  $focusedStoredSessionId: atom<string | null>(null)
}))

vi.mock('@/store/session-states', async importOriginal => ({
  ...(await importOriginal<typeof SessionStatesStore>()),
  knownOwnerForSession,
  ownerConnectionMode,
  previewScopeForRuntime
}))

const mockFocusedSessionIsTile = $focusedSessionIsTile as unknown as WritableAtom<boolean>
const mockFocusedStoredSessionId = $focusedStoredSessionId as unknown as WritableAtom<string | null>
const mockPreviewTabSources = $previewTabSources as unknown as WritableAtom<string[]>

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
    knownOwnerForSession.mockReturnValue(undefined)
    previewScopeForRuntime.mockReturnValue('default')
    mockFocusedStoredSessionId.set(null)
    mockFocusedSessionIsTile.set(false)
    mockPreviewTabSources.set([])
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

  it('resolves and opens a non-focused tile link against that tile session cwd and owner (#166225)', async () => {
    mockFocusedStoredSessionId.set('session-a')
    mockFocusedSessionIsTile.set(false)
    mockPreviewTabSources.set(['docs/guide.md'])

    knownOwnerForSession.mockImplementation(id =>
      id === 'runtime-b' || id === 'session-b'
        ? { connectionId: 'conn-b', mode: 'local', profile: 'profile-b' }
        : undefined
    )
    previewScopeForRuntime.mockImplementation(id => (id === 'runtime-b' ? 'profile-b' : 'default'))

    mountDesktopStub((target, baseDir) => fileTarget(`${baseDir}/${target}`))

    const tileView: SessionView = {
      ...PRIMARY_SESSION_VIEW,
      $cwd: atom('/workspace/tile-b'),
      $runtimeId: atom<string | null>('runtime-b'),
      $storedId: atom<string | null>('session-b'),
      $transcriptStoredId: atom<string | null>('session-b'),
      kind: 'tile'
    }

    render(
      <SessionViewProvider value={tileView}>
        <PreviewAttachment target="docs/guide.md" />
      </SessionViewProvider>
    )

    // Focused session is session-a (primary), so tile-b must NOT appear active
    // even though docs/guide.md is in $previewTabSources.
    const open = await screen.findByRole('button', { name: 'Open preview' })

    await act(async () => {
      fireEvent.click(open)
    })

    expect(window.hermesDesktop?.normalizePreviewTarget).toHaveBeenCalledWith('docs/guide.md', '/workspace/tile-b')
    expect(openPreview).toHaveBeenCalledWith(
      expect.objectContaining({ path: '/workspace/tile-b/docs/guide.md' }),
      'session-b',
      'runtime-b',
      'profile-b',
      'conn-b'
    )
  })

  it('passes null stored owner (not focused fallback) for an unbound tile runtime', async () => {
    mockFocusedStoredSessionId.set('session-a')
    mockFocusedSessionIsTile.set(false)
    knownOwnerForSession.mockImplementation(id =>
      id === 'runtime-draft' ? { connectionId: 'conn-draft', mode: 'local', profile: 'profile-draft' } : undefined
    )
    previewScopeForRuntime.mockImplementation(id => (id === 'runtime-draft' ? 'profile-draft' : 'default'))

    mountDesktopStub((target, baseDir) => fileTarget(`${baseDir}/${target}`))

    const unboundTileView: SessionView = {
      ...PRIMARY_SESSION_VIEW,
      $cwd: atom('/workspace/draft'),
      $runtimeId: atom<string | null>('runtime-draft'),
      $storedId: atom<string | null>(null),
      $transcriptStoredId: atom<string | null>(null),
      kind: 'tile'
    }

    render(
      <SessionViewProvider value={unboundTileView}>
        <PreviewAttachment target="docs/draft.md" />
      </SessionViewProvider>
    )

    const open = await screen.findByRole('button', { name: 'Open preview' })

    await act(async () => {
      fireEvent.click(open)
    })

    expect(openPreview).toHaveBeenCalledWith(
      expect.objectContaining({ path: '/workspace/draft/docs/draft.md' }),
      null,
      'runtime-draft',
      'profile-draft',
      'conn-draft'
    )
  })

  it('passes undefined profile and explicit null connection when the session owner is unknown', async () => {
    knownOwnerForSession.mockReturnValue(undefined)
    previewScopeForRuntime.mockReturnValue('default')
    mountDesktopStub((target, baseDir) => fileTarget(`${baseDir}/${target}`))

    const unknownOwnerView: SessionView = {
      ...PRIMARY_SESSION_VIEW,
      $cwd: atom('/workspace/unknown'),
      $runtimeId: atom<string | null>('runtime-unknown'),
      $storedId: atom<string | null>('session-unknown'),
      $transcriptStoredId: atom<string | null>('session-unknown'),
      kind: 'tile'
    }

    render(
      <SessionViewProvider value={unknownOwnerView}>
        <PreviewAttachment target="docs/guide.md" />
      </SessionViewProvider>
    )

    const open = await screen.findByRole('button', { name: 'Open preview' })

    await act(async () => {
      fireEvent.click(open)
    })

    expect(previewScopeForRuntime).not.toHaveBeenCalled()
    expect(openPreview).toHaveBeenCalledWith(
      expect.objectContaining({ path: '/workspace/unknown/docs/guide.md' }),
      'session-unknown',
      'runtime-unknown',
      undefined,
      null
    )
  })

  it('never auto-stats remote UNC or remote-host file:// targets on render', async () => {
    mountDesktopStub(() => fileTarget('/should-not-run'))

    render(
      <>
        <PreviewAttachment target={String.raw`\\evil\share\secret.md`} />
        <PreviewAttachment target="file://evil/share/secret.md" />
      </>
    )

    await act(async () => {
      await Promise.resolve()
    })

    expect(window.hermesDesktop?.normalizePreviewTarget).not.toHaveBeenCalled()
  })
})
