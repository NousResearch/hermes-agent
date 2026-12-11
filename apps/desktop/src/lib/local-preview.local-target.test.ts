// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// #101683 pipeline invariant: a typed non-previewable normalization result
// (directory / missing) must NOT fall through to the renderer's blind local
// classification, which fabricates a text-preview tab for a path that cannot
// be previewed. A remote backend's paths are not on this machine, so remote
// mode keeps the fabricated fallback the gateway read resolves later.

const { isDesktopFsRemoteMode } = vi.hoisted(() => ({
  isDesktopFsRemoteMode: vi.fn(() => false)
}))

vi.mock('@/lib/desktop-fs', () => ({
  isDesktopFsRemoteMode,
  readDesktopDir: vi.fn(),
  readDesktopFileDataUrl: vi.fn(),
  readDesktopFileText: vi.fn()
}))

import { localPreviewTarget, normalizeOrLocalPreviewTarget } from './local-preview'

const previousDesktop = window.hermesDesktop

function stubNormalization(result: unknown) {
  window.hermesDesktop = {
    normalizePreviewTarget: vi.fn(async () => result)
  } as never
}

describe('normalizeOrLocalPreviewTarget non-previewable results', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    isDesktopFsRemoteMode.mockReturnValue(false)
  })

  afterEach(() => {
    window.hermesDesktop = previousDesktop
  })

  it('returns null for a directory in local mode instead of fabricating a text tab', async () => {
    stubNormalization({
      kind: 'file',
      label: 'historical',
      path: '/work/reports/historical',
      previewKind: 'directory',
      source: '/work/reports/historical',
      url: 'file:///work/reports/historical'
    })

    await expect(normalizeOrLocalPreviewTarget('/work/reports/historical')).resolves.toBeNull()
  })

  it('returns null for a missing path in local mode', async () => {
    stubNormalization({
      kind: 'file',
      label: 'gone.md',
      path: '/work/gone.md',
      previewKind: 'missing',
      source: '/work/gone.md',
      url: 'file:///work/gone.md'
    })

    await expect(normalizeOrLocalPreviewTarget('/work/gone.md')).resolves.toBeNull()
  })

  it('treats a null main-process result as authoritative in local mode', async () => {
    stubNormalization(null)

    await expect(normalizeOrLocalPreviewTarget('/work/nope.md')).resolves.toBeNull()
  })

  it('keeps the gateway-backed fallback for remote-backend directories', async () => {
    isDesktopFsRemoteMode.mockReturnValue(true)
    stubNormalization({
      kind: 'file',
      label: 'srv',
      path: '/srv/reports',
      previewKind: 'directory',
      source: '/srv/reports',
      url: 'file:///srv/reports'
    })

    const fabricated = await normalizeOrLocalPreviewTarget('/srv/reports')

    expect(window.hermesDesktop?.normalizePreviewTarget).not.toHaveBeenCalled()
    expect(fabricated?.kind).toBe('file')
    expect(fabricated?.path).toBe('/srv/reports')
  })

  it('decodes safe Markdown percent-escapes in localPreviewTarget and rejects encoded separators or controls', () => {
    expect(localPreviewTarget('docs/quarter%20one.md', '/workspace')?.path).toBe('/workspace/docs/quarter one.md')
    expect(localPreviewTarget('docs/report%231.md', '/workspace')?.path).toBe('/workspace/docs/report#1.md')
    expect(localPreviewTarget('docs/caf%C3%A9.md', '/workspace')?.path).toBe('/workspace/docs/café.md')
    expect(localPreviewTarget('docs/100%_final.md', '/workspace')?.path).toBe('/workspace/docs/100%_final.md')

    for (const bad of [
      'docs/a%2fb.md',
      'docs/a%2Fb.md',
      'docs/a%5cb.md',
      'docs/a%5Cb.md',
      'docs/a%00b.md',
      'docs/a%1fb.md',
      'docs/a%7fb.md',
      'docs/%2e%2e/secret.md',
      'docs/%2e/a.md',
      'docs/a\nb.md'
    ]) {
      expect(localPreviewTarget(bad, '/workspace'), bad).toBeNull()
    }
  })

  it('resolves percent-encoded relative paths in remote mode without probing local native IPC', async () => {
    isDesktopFsRemoteMode.mockReturnValue(true)
    stubNormalization(null)

    const target = await normalizeOrLocalPreviewTarget('docs/quarter%20one.md', '/srv/repo', {
      owner: { connectionId: 'vps', mode: 'remote', profile: 'work' },
      sessionId: 'session-remote'
    })

    expect(window.hermesDesktop?.normalizePreviewTarget).not.toHaveBeenCalled()
    expect(isDesktopFsRemoteMode).toHaveBeenCalledWith({
      owner: { connectionId: 'vps', mode: 'remote', profile: 'work' },
      sessionId: 'session-remote'
    })
    expect(target?.kind).toBe('file')
    expect(target?.path).toBe('/srv/repo/docs/quarter one.md')
  })
})
