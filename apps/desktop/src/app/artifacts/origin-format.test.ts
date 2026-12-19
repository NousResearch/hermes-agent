import { describe, expect, it } from 'vitest'

import type { SessionInfo, SessionMessage } from '@/types/hermes'

import {
  artifactFormat,
  type ArtifactRecord,
  collectArtifactsForSession,
  loadArtifactsForSessions,
  matchesArtifactFacets
} from './artifact-utils'
import { chatKey, decodeSnapshot, encodeSnapshot } from './item-index-snapshot'

const session = { id: 's1', profile: 'default', title: 'Quarterly' } as unknown as SessionInfo

const messages = [
  { role: 'user', content: '@file:/work/budget.xlsx\n\nSummarize this sheet', timestamp: 1 },
  {
    role: 'tool',
    tool_name: 'read_file',
    content: JSON.stringify({ path: '/work/unrelated.pdf', content: 'see /work/also-unrelated.docx' }),
    timestamp: 2
  },
  { role: 'user', content: 'compare with /work/typed-path.csv please', timestamp: 3 },
  { role: 'user', content: 'and this one:\n@file:/work/typed-ref.xlsx', timestamp: 3 },
  { role: 'assistant', content: 'Saved the summary to /work/summary.pdf', timestamp: 4 }
] as unknown as SessionMessage[]

describe('artifact origin and format facets', () => {
  it('indexes explicit uploads beside generated files, never paths a tool read or prose mentioned', () => {
    const records = collectArtifactsForSession(session, messages)
    const byLabel = Object.fromEntries(records.map(record => [record.label, record]))

    expect(Object.keys(byLabel).sort()).toEqual(['budget.xlsx', 'summary.pdf'])
    expect(byLabel['budget.xlsx']).toMatchObject({ origin: 'uploaded' })
    expect(byLabel['summary.pdf']).toMatchObject({ origin: 'generated' })

    expect(artifactFormat(byLabel['budget.xlsx']!.value)).toBe('spreadsheet')
    expect(artifactFormat(byLabel['summary.pdf']!.value)).toBe('pdf')

    const uploadedSheets = records.filter(record => matchesArtifactFacets(record, 'uploaded', 'spreadsheet'))
    const generatedPdfs = records.filter(record => matchesArtifactFacets(record, 'generated', 'pdf'))

    expect(uploadedSheets.map(record => record.label)).toEqual(['budget.xlsx'])
    expect(generatedPdfs.map(record => record.label)).toEqual(['summary.pdf'])
  })

  it('keeps the file the agent wrote where the user uploaded one, across pages and a stored snapshot', async () => {
    const shared = [
      { role: 'user', content: '@file:/work/chart.png\n\nRedraw this', timestamp: 1 },
      { role: 'assistant', content: 'Overwrote it: MEDIA:/work/chart.png', timestamp: 2 },
      { role: 'user', content: '@file:/work/chart.png', timestamp: 3 }
    ] as unknown as SessionMessage[]

    const origins = (records: ArtifactRecord[]) => records.map(record => `${record.origin}:${record.value}`).sort()
    const expected = ['generated:/work/chart.png', 'uploaded:/work/chart.png']

    const records = collectArtifactsForSession(session, shared, 'latest')

    expect(origins(records)).toEqual(expected)
    expect(new Set(records.map(record => record.id)).size).toBe(2)

    // One message per page: the upload and the output arrive in different pages.
    const paged = await loadArtifactsForSessions(
      [session],
      async (_row, page) => ({
        messages: shared.slice(page.offset, page.offset + 1),
        pagination: { limit: 1, offset: page.offset, order: 'oldest', returned: 1 }
      }),
      { occurrence: 'latest' }
    )

    expect(origins(paged.artifacts)).toEqual(expected)
    for (const items of [records, paged.artifacts]) {
      const uploaded = items.find(item => item.origin === 'uploaded')!
      const generated = items.find(item => item.origin === 'generated')!
      expect(uploaded.timestamp).toBeGreaterThan(generated.timestamp)
    }

    const chat = {
      key: chatKey('local', 'default', 's1'),
      sessionId: 's1',
      profile: 'default',
      connectionId: 'local',
      title: 'Quarterly',
      lastActive: 1,
      marker: null,
      updatedAt: 1,
      items: records
    }

    const stored = decodeSnapshot(encodeSnapshot({ checkedAt: 1, chats: { [chat.key]: chat }, removed: {} }))
    const restored = stored.chats[chat.key]!.items

    expect(origins(restored)).toEqual(expected)
    expect(restored.map(record => record.id).sort()).toEqual(records.map(record => record.id).sort())
  })

  it('indexes every composer attachment shape, resolving workspace refs only against the owning workspace', () => {
    const owned = { ...session, cwd: '/home/me/proj' } as SessionInfo

    const turns = [
      // file.attach's workspace-relative ref (`_attachment_ref_path`) ahead of the typed text.
      { role: 'user', content: '@file:docs/budget.xlsx\n@file:"notes/q3 plan.pdf"\n\nSummarize', timestamp: 1 },
      // Projected native image turn and audio/video clip hints.
      { role: 'user', content: 'Look\n\n@image:/home/me/.hermes/images/shot.png', timestamp: 2 },
      {
        role: 'user',
        content: 'Listen\n\n[Audio attached at: /home/me/clip.mp3 | 0:03]\n[Video attached at: /home/me/v.mp4]',
        timestamp: 3
      },
      // Never: traversal, home-relative, a folder, a ref typed mid-prose, a bare path in prose.
      { role: 'user', content: '@file:../secrets/key.pdf\n@file:~/x.pdf\n@folder:docs\n\nhi', timestamp: 4 },
      { role: 'user', content: 'see\n@file:docs/typed.csv and /home/me/proj/mentioned.pdf', timestamp: 5 },
      { role: 'user', content: '@file:https://example.org/doc.pdf', timestamp: 6 },
      { role: 'user', content: '```\n@image:/work/example.png\n[Audio attached at: /work/demo.wav]\n```', timestamp: 7 }
    ] as unknown as SessionMessage[]

    const values = collectArtifactsForSession(owned, turns).map(record => [record.value, record.origin])

    expect(values).toEqual([
      ['/home/me/proj/docs/budget.xlsx', 'uploaded'],
      ['/home/me/proj/notes/q3 plan.pdf', 'uploaded'],
      ['/home/me/.hermes/images/shot.png', 'uploaded'],
      ['/home/me/clip.mp3', 'uploaded'],
      ['/home/me/v.mp4', 'uploaded']
    ])

    // No owning workspace: a relative ref is never resolved against an ambient directory.
    const unowned = collectArtifactsForSession(session, turns.slice(0, 1)).map(record => record.value)

    expect(unowned).toEqual([])
  })

  it('reads the format from a data URL media type, not a filename', () => {
    expect(artifactFormat('data:image/png;base64,AAAA')).toBe('image')
    expect(artifactFormat('https://example.com/report')).toBe('web')
    expect(artifactFormat('/x/deck.pptx')).toBe('presentation')
  })
})
