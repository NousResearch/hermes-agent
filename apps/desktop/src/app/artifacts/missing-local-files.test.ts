import { afterEach, describe, expect, it, vi } from 'vitest'

const { stat } = vi.hoisted(() => ({ stat: vi.fn() }))

vi.mock('@/api/client', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  hermesApiAs: stat
}))

import { BrowserApiError } from '@/lib/browser-transport'
import type { SessionInfo, SessionMessage } from '@/types/hermes'

import { type ArtifactRecord, dropMissingLocalFiles, readSessionArtifacts } from './artifact-utils'

function makeSession(overrides: Partial<SessionInfo> = {}): SessionInfo {
  return {
    ended_at: null,
    id: 'session-1',
    input_tokens: 0,
    is_active: false,
    last_active: 1000,
    message_count: 1,
    model: null,
    output_tokens: 0,
    preview: null,
    source: null,
    started_at: 1000,
    title: 'Session',
    tool_call_count: 0,
    connection_id: 'local',
    profile: 'default',
    ...overrides
  }
}

function record(overrides: Partial<ArtifactRecord>): ArtifactRecord {
  const value = overrides.value ?? '/work/kept.png'

  return {
    href: value,
    id: `${overrides.kind ?? 'file'}:${value}`,
    kind: 'file',
    label: value.split('/').at(-1) ?? value,
    sessionId: 'session-1',
    sessionTitle: 'Session',
    timestamp: 2_000_000,
    value,
    ...overrides
  }
}

function assistant(content: string): SessionMessage {
  return { content, role: 'assistant', timestamp: 2000 }
}

/** One-page transcript: no pagination metadata makes `readSessionArtifacts` stop after the page. */
const onePage =
  (messages: SessionMessage[]) =>
  async (): Promise<{ messages: SessionMessage[] }> => ({ messages })

function fileNotFound(): BrowserApiError {
  return new BrowserApiError(404, '{"detail":"File not found"}')
}

afterEach(() => {
  stat.mockReset()
})

describe('dropMissingLocalFiles', () => {
  it("drops a path only on the handler's File not found 404, through the session's own owner", async () => {
    stat.mockImplementation(async (_owner: unknown, request: { path: string }) => {
      if (request.path.includes(encodeURIComponent('/work/gone.png'))) {
        throw fileNotFound()
      }

      return { path: '/work/kept.png', size: 1 }
    })

    const kept = await dropMissingLocalFiles(makeSession({ connection_id: 'conn-2', profile: 'work' }), [
      record({ kind: 'image', value: '/work/kept.png' }),
      record({ kind: 'image', value: '/work/gone.png' })
    ])

    expect(kept.map(artifact => artifact.value)).toEqual(['/work/kept.png'])
    expect(stat).toHaveBeenCalledTimes(2)
    expect(stat).toHaveBeenNthCalledWith(
      1,
      { connectionId: 'conn-2', profile: 'work' },
      { path: '/api/fs/stat?path=%2Fwork%2Fkept.png' }
    )
  })

  it('keeps the record for any outcome other than a file-not-found verdict', async () => {
    const failures = [
      new BrowserApiError(500, 'Internal Server Error'),
      new Error('offline'),
      new BrowserApiError(404, '{"detail":"No such API endpoint: /api/fs/stat"}'),
      new BrowserApiError(404, '{"detail":"Session not found"}'),
      new BrowserApiError(
        404,
        JSON.stringify({ detail: 'File not found on the gateway host: the path may live inside the agent sandbox' })
      ),
      new Error('404: {"detail":"Session not found"}')
    ]
    failures.forEach(error => stat.mockRejectedValueOnce(error))

    const artifacts = failures.map((_, index) => record({ value: `/work/keep-${index}.png` }))

    await expect(dropMissingLocalFiles(makeSession(), artifacts)).resolves.toEqual(artifacts)
  })

  it('reads a file-not-found verdict out of Electron IPC error messages', async () => {
    stat
      .mockRejectedValueOnce(new Error('404: {"detail":"File not found"}'))
      .mockRejectedValueOnce(
        new Error("Error invoking remote method 'hermes:api': Error: 404: {\"detail\":\"File not found\"}")
      )
      .mockRejectedValueOnce(new Error('404: {"detail":"No such API endpoint: /api/fs/stat"}'))

    const kept = await dropMissingLocalFiles(makeSession(), [
      record({ value: '/work/direct.png' }),
      record({ value: '/work/wrapped.png' }),
      record({ value: '/work/unrouted.png' })
    ])

    expect(kept.map(artifact => artifact.value)).toEqual(['/work/unrouted.png'])
  })

  it('never stats links or values that need gateway path resolution', async () => {
    const artifacts = [
      record({ kind: 'link', value: 'https://example.com/report' }),
      record({ value: 'file:///work/report.png' }),
      record({ value: '~/report.png' }),
      record({ value: 'report.md' })
    ]

    await expect(dropMissingLocalFiles(makeSession(), artifacts)).resolves.toEqual(artifacts)
    expect(stat).not.toHaveBeenCalled()
  })

  it('checks Windows drive and UNC paths too', async () => {
    stat.mockRejectedValue(fileNotFound())

    const kept = await dropMissingLocalFiles(makeSession(), [
      record({ value: 'C:\\work\\drive.png' }),
      record({ value: '\\\\server\\share\\unc.png' })
    ])

    expect(kept).toEqual([])
    expect(stat).toHaveBeenCalledTimes(2)
  })

  it('stats each path once per scan', async () => {
    stat.mockResolvedValue({})

    const artifacts = [
      record({ value: '/work/same.png' }),
      record({ value: '/work/same.png', sessionId: 'session-2' }),
      record({ kind: 'image', value: '/work/same.png' })
    ]

    await expect(dropMissingLocalFiles(makeSession(), artifacts)).resolves.toHaveLength(3)
    expect(stat).toHaveBeenCalledTimes(1)
  })

  it('caps how many stats are in flight', async () => {
    let active = 0
    let peak = 0
    stat.mockImplementation(async () => {
      active += 1
      peak = Math.max(peak, active)
      await new Promise(resolve => setTimeout(resolve, 1))
      active -= 1

      return {}
    })

    const artifacts = Array.from({ length: 13 }, (_, index) => record({ value: `/work/file-${index}.png` }))

    await expect(dropMissingLocalFiles(makeSession(), artifacts)).resolves.toHaveLength(13)
    expect(stat).toHaveBeenCalledTimes(13)
    expect(peak).toBeLessThanOrEqual(6)
  })
})

describe('readSessionArtifacts with missing local files', () => {
  it('drops records the gateway reports gone, keeps the rest and sends no session_id', async () => {
    stat.mockImplementation(async (_owner: unknown, request: { path: string }) => {
      if (request.path.includes(encodeURIComponent('/work/gone.png'))) {
        throw fileNotFound()
      }

      return { path: '/work/kept.png', size: 1 }
    })

    const read = await readSessionArtifacts(
      makeSession(),
      onePage([
        assistant('Old: **MEDIA: /work/gone.png**'),
        assistant('Old: **MEDIA: /work/kept.png**'),
        assistant('Link: https://example.com/docs')
      ])
    )

    expect(read.failures).toEqual([])
    expect(read.artifacts.map(artifact => artifact.value)).toEqual(['/work/kept.png', 'https://example.com/docs'])
    const request = stat.mock.calls[0]?.[1] as { path: string }
    expect(request.path.startsWith('/api/fs/stat?')).toBe(true)
    expect(request.path).not.toContain('session_id')
  })

  it('keeps the record when the stat route is unavailable (inconclusive)', async () => {
    stat.mockRejectedValue(new Error('fetch failed'))

    const read = await readSessionArtifacts(makeSession(), onePage([assistant('Old: **MEDIA: /work/kept.png**')]))

    expect(read.failures).toEqual([])
    expect(read.artifacts.map(artifact => artifact.value)).toEqual(['/work/kept.png'])
  })
})
