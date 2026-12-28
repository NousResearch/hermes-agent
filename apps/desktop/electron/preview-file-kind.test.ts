import { describe, expect, it } from 'vitest'

import { mimeTypeForPath, previewFileKind } from './preview-file-kind'

describe('previewFileKind', () => {
  it.each(['.mid', '.midi'])('routes binary %s files to the MIDI preview', ext => {
    const mime = mimeTypeForPath('song' + ext.toUpperCase())

    expect(mime).toBe('audio/midi')
    expect(previewFileKind(ext, mime, true)).toBe('midi')
  })

  it('preserves the other binary preview routes', () => {
    expect(previewFileKind('.png', 'image/png', true)).toBe('image')
    expect(previewFileKind('.pdf', 'application/pdf', true)).toBe('pdf')
    expect(previewFileKind('.dat', 'application/octet-stream', true)).toBe('binary')
  })
})
