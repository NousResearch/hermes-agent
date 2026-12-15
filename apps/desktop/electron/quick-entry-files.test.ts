import { describe, expect, it } from 'vitest'

import { parseQuickEntrySubmit } from './quick-entry'
import { createQuickEntryFileStage } from './quick-entry-files'

function stage(existing: Set<string>) {
  let n = 0

  return createQuickEntryFileStage({
    newId: () => `f${++n}`,
    stat: async file => (existing.has(file) ? { isFile: true } : null)
  })
}

const noImage = async () => null

describe('Quick Entry file staging', () => {
  it('holds a dropped file locally and resolves it only at send, still on disk', async () => {
    const disk = new Set(['/home/u/report.pdf'])
    const files = stage(disk)

    expect(await files.stage(1, 'relative.pdf')).toBeNull()
    expect(await files.stage(1, '/home/u/missing.pdf')).toBeNull()
    const held = await files.stage(1, '/home/u/report.pdf')
    expect(held).toEqual({ id: 'f1', label: 'report.pdf' })
    // Another window cannot spend this window's handle.
    expect(await files.claim(2, ['f1'])).toEqual({ expired: true })

    const sent = await parseQuickEntrySubmit(
      { fileAttachments: ['f1'], target: 'current', text: 'summarize' },
      noImage,
      ids => files.claim(1, ids)
    )
    expect(sent).toEqual({
      files: [{ label: 'report.pdf', path: '/home/u/report.pdf' }],
      image: null,
      target: 'current',
      text: 'summarize'
    })
  })

  it('refuses a send whose file vanished after the drop and keeps the handle for a retry', async () => {
    const disk = new Set(['/home/u/report.pdf'])
    const files = stage(disk)
    await files.stage(1, '/home/u/report.pdf')
    disk.delete('/home/u/report.pdf')

    const refused = await parseQuickEntrySubmit(
      { fileAttachments: ['f1'], target: 'current', text: 'summarize' },
      noImage,
      ids => files.claim(1, ids)
    )
    expect(refused).toEqual({
      refusal: expect.objectContaining({ code: 'file-missing', missing: ['report.pdf'], ok: false, retryable: true })
    })
    expect(files.heldCount(1)).toBe(1)

    // Cancel (window hidden) drops every handle; nothing was ever uploaded.
    files.clear(1)
    expect(await files.claim(1, ['f1'])).toEqual({ expired: true })
  })
})
