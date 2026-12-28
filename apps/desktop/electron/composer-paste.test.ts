import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it } from 'vitest'

import { COMPOSER_PASTES_DIRNAME, writeComposerAttachment, writeComposerPaste } from './composer-paste'

const scratch: string[] = []

afterEach(() => {
  for (const dir of scratch.splice(0)) {
    fs.rmSync(dir, { force: true, recursive: true })
  }
})

describe('writeComposerPaste', () => {
  it('lands the paste directly under <HERMES_HOME>/composer-pastes so the backend admits it', async () => {
    const hermesHome = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-home-'))
    scratch.push(hermesHome)

    const filePath = await writeComposerPaste(hermesHome, 'pasted body')

    expect(path.dirname(filePath)).toBe(path.join(hermesHome, COMPOSER_PASTES_DIRNAME))
    expect(fs.readFileSync(filePath, 'utf8')).toBe('pasted body')
  })
})

describe('writeComposerAttachment', () => {
  it.each(['take.caf', 'README', 'étude #1 🎹.scoredata', 'archive.tar.gz', '.gitignore'])('preserves %s and its bytes across repeated drops', async name => {
    const userData = fs.mkdtempSync(path.join(os.tmpdir(), 'composer-'))
    scratch.push(userData)
    const bytes = Buffer.from([0, 128, 255])
    const first = await writeComposerAttachment(userData, bytes, name)
    const second = await writeComposerAttachment(userData, Buffer.from('new'), name)

    expect(path.basename(first)).toBe(name)
    expect(path.basename(second)).toBe(name)
    expect(fs.readFileSync(first)).toEqual(bytes)
    expect(fs.readFileSync(second, 'utf8')).toBe('new')
  })

  it.each([
    ['../outside.zip', 'outside.zip'],
    ['C:\\docs\\note.txt', 'note.txt'],
    ['..', 'attachment'],
    ['', 'attachment'],
    ['CON.txt', '_CON.txt']
  ])('keeps %j under the app-owned directory', async (name, expected) => {
    const userData = fs.mkdtempSync(path.join(os.tmpdir(), 'composer-'))
    scratch.push(userData)
    const saved = await writeComposerAttachment(userData, Buffer.from('abc'), name)

    expect(path.basename(saved)).toBe(expected)
    expect(path.dirname(path.dirname(saved))).toBe(path.join(userData, 'composer-files'))
    expect(fs.readFileSync(saved, 'utf8')).toBe('abc')
  })

  it('caps overly long UTF-8 filenames while preserving the extension', async () => {
    const userData = fs.mkdtempSync(path.join(os.tmpdir(), 'composer-'))
    scratch.push(userData)
    const longName = `${'🎹'.repeat(80)}.mid`
    const saved = await writeComposerAttachment(userData, Buffer.from('MThd'), longName)
    const base = path.basename(saved)

    expect(base.endsWith('.mid')).toBe(true)
    expect(Buffer.byteLength(base, 'utf8')).toBeLessThanOrEqual(200)
    expect(fs.readFileSync(saved, 'utf8')).toBe('MThd')
  })
})
