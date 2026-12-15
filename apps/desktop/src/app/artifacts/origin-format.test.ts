import { describe, expect, it } from 'vitest'

import type { SessionInfo, SessionMessage } from '@/types/hermes'

import { artifactFormat, collectArtifactsForSession, matchesArtifactFacets } from './artifact-utils'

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

  it('reads the format from a data URL media type, not a filename', () => {
    expect(artifactFormat('data:image/png;base64,AAAA')).toBe('image')
    expect(artifactFormat('https://example.com/report')).toBe('web')
    expect(artifactFormat('/x/deck.pptx')).toBe('presentation')
  })
})
