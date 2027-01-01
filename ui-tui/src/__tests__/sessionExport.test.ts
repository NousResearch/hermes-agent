import { existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { describe, expect, it } from 'vitest'

import { writeSessionExport } from '../lib/sessionExport.js'

describe('/save never replaces an existing file unless asked', () => {
  it('keeps notes.md and writes notes-2.md; overwrite replaces it', () => {
    const dir = mkdtempSync(join(process.env.TMPDIR || tmpdir(), 'tui-save-'))
    writeFileSync(join(dir, 'notes.md'), 'MY NOTES')

    const first = writeSessionExport({ content: 'EXPORT', format: 'md' }, 'notes.md', dir)

    expect(first).toEqual({ kept: 'notes.md', path: join(dir, 'notes-2.md') })
    expect(readFileSync(join(dir, 'notes.md'), 'utf8')).toBe('MY NOTES')
    expect(readFileSync(join(dir, 'notes-2.md'), 'utf8')).toBe('EXPORT')

    expect(writeSessionExport({ content: 'NEW', format: 'md' }, 'notes.md', dir, true)).toEqual({
      path: join(dir, 'notes.md')
    })
    expect(readFileSync(join(dir, 'notes.md'), 'utf8')).toBe('NEW')

    mkdirSync(join(dir, 'docs'))
    expect(() => writeSessionExport({ content: 'EXPORT', format: 'md' }, 'docs', dir)).toThrow(/EISDIR/)
    expect(existsSync(join(dir, 'docs-2'))).toBe(false)
  })
})
