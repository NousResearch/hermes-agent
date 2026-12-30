// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// #101683 pipeline invariant: a typed non-previewable normalization result
// (directory / missing) must NOT fall through to the renderer's blind local
// classification, which fabricates a text-preview tab for a path that cannot
// be previewed. A remote backend's paths are not on this machine, so remote
// mode keeps the fabricated fallback the gateway read resolves later.

const { isDesktopFsRemoteMode, resolveAgentHostPath } = vi.hoisted(() => ({
  isDesktopFsRemoteMode: vi.fn((_scope?: unknown) => false),
  resolveAgentHostPath: vi.fn(async (_path?: string): Promise<null | string> => null)
}))

vi.mock('@/lib/agent-path', () => ({ resolveAgentHostPath }))

vi.mock('@/lib/desktop-fs', () => ({
  desktopFsSessionOwner: () => ({ profile: 'work' }),
  isDesktopFsRemoteMode,
  readDesktopDir: vi.fn(),
  readDesktopFileDataUrl: vi.fn(),
  readDesktopFileText: vi.fn()
}))

import { normalizeOrLocalPreviewTarget } from './local-preview'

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

  it('retries a missing docker container path with its host path (#143098)', async () => {
    const hostTarget = {
      kind: 'file',
      label: 'report.md',
      path: '/home/user/projects/report.md',
      previewKind: 'text',
      source: '/home/user/projects/report.md',
      url: 'file:///home/user/projects/report.md'
    }

    window.hermesDesktop = {
      normalizePreviewTarget: vi.fn(async (target: string) =>
        target === hostTarget.path ? hostTarget : { ...hostTarget, path: target, previewKind: 'missing' }
      )
    } as never
    resolveAgentHostPath.mockResolvedValueOnce(hostTarget.path)

    await expect(normalizeOrLocalPreviewTarget('/workspace/report.md', null, { sessionId: 'sess-1' })).resolves.toEqual(
      {
        ...hostTarget,
        agentFile: { owner: { profile: 'work' }, path: '/workspace/report.md', sessionId: 'sess-1' },
        source: '/workspace/report.md'
      }
    )
    expect(resolveAgentHostPath).toHaveBeenCalledWith('/workspace/report.md', { sessionId: 'sess-1' })

    // A line link names no file as written; edits must be saved to the file, not to `report.md:42`.
    resolveAgentHostPath.mockImplementation(async (path?: string) =>
      path === '/workspace/report.md' ? hostTarget.path : null
    )
    await expect(
      normalizeOrLocalPreviewTarget('/workspace/report.md:42', null, { sessionId: 'sess-1' })
    ).resolves.toMatchObject({
      agentFile: { path: '/workspace/report.md' },
      path: hostTarget.path,
      source: '/workspace/report.md:42'
    })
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

    expect(fabricated?.kind).toBe('file')
    expect(fabricated?.path).toBe('/srv/reports')
  })

  it("drops a line number before asking another machine's gateway from a local window", async () => {
    isDesktopFsRemoteMode.mockImplementation((scope?: unknown) => Boolean(scope))

    const target = await normalizeOrLocalPreviewTarget('src/orders.py:42', '/srv/app', { sessionId: 'remote-chat' })

    expect(target?.path).toBe('/srv/app/src/orders.py')
  })
})
