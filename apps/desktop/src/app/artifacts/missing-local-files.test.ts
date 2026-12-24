import { afterEach, describe, expect, it, vi } from 'vitest'

const { stat } = vi.hoisted(() => ({ stat: vi.fn() }))

vi.mock('@/api/client', async importOriginal => ({
  ...(await importOriginal<typeof import('@/api/client')>()),
  hermesApi: stat
}))

import { BrowserApiError } from '@/lib/browser-transport'
import type { SessionInfo, SessionMessage } from '@/types/hermes'

import { dropMissingLocalFiles, readSessionArtifacts, type ArtifactRecord } from './artifact-utils'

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

afterEach(() => {
  stat.mockReset()
})

describe('dropMissingLocalFiles', () => {
  it('drops a local file record only when the gateway answers 404', async () => {
    stat.mockImplementation(async (request: { path: string }) => {
      if (request.path.includes(encodeURIComponent('/work/gone.png'))) {
        throw new BrowserApiError(404, 'File not found')
      }

      return { path: '/work/kept.png', size: 1 }
    })

    const kept = await dropMissingLocalFiles([
      record({ kind: 'image', value: '/work/kept.png' }),
      record({ kind: 'image', value: '/work/gone.png' })
    ])

    expect(kept.map(artifact => artifact.value)).toEqual(['/work/kept.png'])
    expect(stat).toHaveBeenCalledTimes(2)
  })

  it('keeps the record when the stat fails for any reason other than a 404', async () => {
    stat
      .mockRejectedValueOnce(new BrowserApiError(500, 'Internal Server Error'))
      .mockRejectedValueOnce(new Error('offline'))

    const artifacts = [record({ value: '/work/a.png' }), record({ value: '/work/b.png' })]

    await expect(dropMissingLocalFiles(artifacts)).resolves.toEqual(artifacts)
  })

  it('never stats links, Windows paths or relative values', async () => {
    const artifacts = [
      record({ kind: 'link', value: 'https://example.com/report' }),
      record({ value: 'C:\\work\\report.png' }),
      record({ value: 'report.md' })
    ]

    await expect(dropMissingLocalFiles(artifacts)).resolves.toEqual(artifacts)
    expect(stat).not.toHaveBeenCalled()
  })
})

describe('readSessionArtifacts with missing local files', () => {
  it('drops records the gateway reports gone and keeps what still exists', async () => {
    stat.mockImplementation(async (request: { path: string }) => {
      if (request.path.includes(encodeURIComponent('/work/gone.png'))) {
        throw new BrowserApiError(404, 'File not found')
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
  })

  it('keeps the record when the stat route is unavailable (inconclusive)', async () => {
    stat.mockRejectedValue(new Error('fetch failed'))

    const read = await readSessionArtifacts(makeSession(), onePage([assistant('Old: **MEDIA: /work/kept.png**')]))

    expect(read.failures).toEqual([])
    expect(read.artifacts.map(artifact => artifact.value)).toEqual(['/work/kept.png'])
  })
})
