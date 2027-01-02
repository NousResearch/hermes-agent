import { describe, expect, it } from 'vitest'

import { decodePreviewTabs } from './preview'

describe('persisted preview migration', () => {
  it('upgrades a pre-PDF remote tab from binary to pdf', () => {
    const source = '/remote/.hermes/desktop-attachments/spec.pdf'

    const [restored] = decodePreviewTabs(
      JSON.stringify([
        {
          id: `file:file://${source}`,
          target: {
            binary: true,
            kind: 'file',
            label: 'spec.pdf',
            large: true,
            path: source,
            previewKind: 'binary',
            source,
            url: `file://${source}`
          }
        }
      ])
    )

    expect(restored?.target.previewKind).toBe('pdf')
  })

  it.each([
    ['report.PDF', 'file:///cache/id'],
    ['report', 'file:///docs/report.PDF?page=2']
  ])('restores a legacy binary PDF with source %s and URL %s', (source, url) => {
    const target = { kind: 'file', label: 'report', path: '/cache/id', previewKind: 'binary', source, url }
    const [tab] = decodePreviewTabs(JSON.stringify([{ id: 'file:file:///cache/id', target }]))
    expect(tab?.target.previewKind).toBe('pdf')
  })

  it('leaves a persisted non-PDF binary tab unchanged', () => {
    const source = '/work/archive.zip'

    const [restored] = decodePreviewTabs(
      JSON.stringify([
        {
          id: `file:file://${source}`,
          target: {
            binary: true,
            kind: 'file',
            label: 'archive.zip',
            path: source,
            previewKind: 'binary',
            source,
            url: `file://${source}`
          }
        }
      ])
    )

    expect(restored?.target.previewKind).toBe('binary')
  })

  it.each(['report.pdf#notes', 'report.pdf?draft'])('treats %s as a literal filesystem path', sourceName => {
    const source = `/work/${sourceName}`

    const [restored] = decodePreviewTabs(
      JSON.stringify([
        {
          id: `file:file://${encodeURI(source)}`,
          target: {
            binary: true,
            kind: 'file',
            label: sourceName,
            path: source,
            previewKind: 'binary',
            source,
            url: `file:///work/${encodeURIComponent(sourceName)}`
          }
        }
      ])
    )

    expect(restored?.target.previewKind).toBe('binary')
  })

  it('upgrades persisted binary or legacy text MIDI tabs to midi', () => {
    for (const [filename, prevKind] of [
      ['sketch.mid', 'binary'],
      ['arrangement.MIDI', 'binary'],
      ['remote-demo.mid', 'text']
    ] as const) {
      const source = `/work/${filename}`
      const [restored] = decodePreviewTabs(
        JSON.stringify([
          {
            id: `file:file://${source}`,
            target: {
              binary: prevKind === 'binary',
              kind: 'file',
              label: filename,
              path: source,
              previewKind: prevKind,
              source,
              url: `file://${source}`
            }
          }
        ])
      )

      expect(restored?.target.previewKind).toBe('midi')
    }
  })

  it('keeps the current text path when the original relative source was MIDI', () => {
    const target = {
      kind: 'file', label: 'song.txt', path: '/work/song.txt', previewKind: 'text',
      source: 'song.mid', url: 'file:///work/song.txt'
    }
    const [tab] = decodePreviewTabs(JSON.stringify([{ id: 'file:file:///work/song.mid', target }]))
    expect(tab?.target.previewKind).toBe('text')
  })

  it('does not overwrite a non-binary PDF preview kind', () => {
    const source = '/work/spec.pdf'

    const [restored] = decodePreviewTabs(
      JSON.stringify([
        {
          id: `file:file://${source}`,
          target: {
            kind: 'file',
            label: 'spec.pdf',
            path: source,
            previewKind: 'text',
            source,
            url: `file://${source}`
          }
        }
      ])
    )

    expect(restored?.target.previewKind).toBe('text')
  })
})
