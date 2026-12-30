import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it } from 'vitest'

import { COMPOSER_PASTES_DIRNAME, writeComposerPaste } from './composer-paste'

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

  it.skipIf(process.platform === 'win32').each([
    { managed: false, dirMode: 0o700, fileMode: 0o600, who: 'owner-only, closing a folder an older version left open' },
    { managed: true, dirMode: 0o755, fileMode: 0o644, who: 'readable by the service account of a managed home' }
  ])('leaves a paste $who', async ({ dirMode, fileMode, managed }) => {
    const hermesHome = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-home-'))
    scratch.push(hermesHome)
    const dir = path.join(hermesHome, COMPOSER_PASTES_DIRNAME)
    fs.mkdirSync(dir)
    fs.chmodSync(dir, 0o755)
    const umask = process.umask(0o022)

    if (managed) {
      fs.writeFileSync(path.join(hermesHome, '.managed'), '')
    }

    try {
      const filePath = await writeComposerPaste(hermesHome, 'API_KEY=made-up')

      expect(fs.statSync(filePath).mode & 0o777).toBe(fileMode)
      expect(fs.statSync(dir).mode & 0o777).toBe(dirMode)
    } finally {
      process.umask(umask)
    }
  })
})
