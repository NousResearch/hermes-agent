/** @vitest-environment jsdom */
import { unzipSync } from 'fflate'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { ArtifactRecord } from '@/app/artifacts/artifact-utils'

const downloadBlob = vi.fn()
const libraryItemBytes = vi.fn()
const notify = vi.fn()
const downloadItem = vi.fn()

vi.mock('@/lib/download', () => ({ downloadBlob }))
vi.mock('@/store/notifications', () => ({ notify }))
vi.mock('./library-actions', () => ({ downloadItem }))
vi.mock('./library-bytes', () => ({ libraryItemBytes }))

const { downloadLibraryPicks } = await import('./library-zip')

const item = (value: string, label: string, kind: ArtifactRecord['kind'] = 'image'): ArtifactRecord =>
  ({
    href: value,
    id: value,
    kind,
    label,
    profile: 'default',
    sessionId: 'chat-1',
    sessionTitle: 'Chat',
    timestamp: 0,
    value
  }) as ArtifactRecord

/** Base64 bodies run to megabytes; the ZIP name field must never carry one. */
const INLINE_PNG = `data:image/png;base64,${'A'.repeat(4_000)}`

const entryNames = async (): Promise<string[]> => {
  const blob = downloadBlob.mock.calls[0]?.[0] as Blob

  return Object.keys(unzipSync(new Uint8Array(await blob.arrayBuffer()))).sort()
}

describe('Library ZIP entry names', () => {
  beforeEach(() => {
    downloadBlob.mockReset()
    libraryItemBytes.mockReset().mockResolvedValue({ bytes: Uint8Array.of(1, 2, 3), mime: 'image/png' })
    notify.mockReset()
    downloadItem.mockReset()
  })

  it('names inline data images from their type, never from the data URL body', async () => {
    await downloadLibraryPicks(
      [
        { chat: undefined, item: item(INLINE_PNG, INLINE_PNG) },
        { chat: undefined, item: item(INLINE_PNG, 'Chart') },
        { chat: undefined, item: item('/work/report.pdf', 'report.pdf', 'file') }
      ],
      () => {}
    )

    const names = await entryNames()
    expect(names).toEqual(['Chart.png', 'image.png', 'report.pdf'])

    for (const name of names) {
      expect(new TextEncoder().encode(name).length).toBeLessThan(64)
    }
  })

  it('keeps a very long real file name under the byte cap without losing its extension', async () => {
    await downloadLibraryPicks(
      [
        { chat: undefined, item: item(`/work/${'deep-'.repeat(60)}report.md`, 'report.md', 'file') },
        { chat: undefined, item: item('/work/notes.md', 'notes.md', 'file') }
      ],
      () => {}
    )

    const names = await entryNames()
    const long = names.find(name => name !== 'notes.md')

    expect(names).toContain('notes.md')
    expect(long?.endsWith('.md')).toBe(true)
    expect(new TextEncoder().encode(long ?? '').length).toBeLessThanOrEqual(180)
  })
})
