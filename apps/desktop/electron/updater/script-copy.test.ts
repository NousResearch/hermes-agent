import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it, vi } from 'vitest'

import { copyScriptBytes } from './script-copy'

/** What libuv reports for CopyFileW's ERROR_ENCRYPTION_FAILED: no errno mapping, so `UNKNOWN`. */
function encryptionFailure(): Error {
  return Object.assign(new Error('UNKNOWN: unknown error, copyfile'), { code: 'UNKNOWN', errno: -4094 })
}

const tempDirs: string[] = []

function fixture(name: string): { dir: string; source: string; destination: string } {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'script-copy-'))
  tempDirs.push(dir)
  const source = path.join(dir, name)
  const destination = path.join(dir, 'staged', name)
  fs.mkdirSync(path.dirname(destination))
  fs.writeFileSync(source, 'Write-Output staged\r\n', 'utf8')

  return { dir, source, destination }
}

afterEach((): void => {
  vi.restoreAllMocks()

  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()

    if (dir) {
      fs.rmSync(dir, { recursive: true, force: true })
    }
  }
})

describe('copyScriptBytes', () => {
  it('writes the source bytes to a new destination and replaces an existing one', async () => {
    const { source, destination } = fixture('stage-msix-update.ps1')

    await copyScriptBytes(source, destination)
    expect(fs.readFileSync(destination)).toEqual(fs.readFileSync(source))

    fs.writeFileSync(destination, 'stale')
    await copyScriptBytes(source, destination)
    expect(fs.readFileSync(destination)).toEqual(fs.readFileSync(source))
  })

  it('gives the destination a plain file mode instead of carrying the source attributes over', async () => {
    const { dir, source, destination } = fixture('stage-msix-update.ps1')
    // CopyFileW copies attributes — this read-only bit, and in the MSIX the EFS `Encrypted`
    // attribute — onto the destination; Windows 11 Home cannot create that file. A file written
    // next to it is the umask-independent reference for "a plain new file".
    fs.chmodSync(source, 0o444)
    const plain = path.join(dir, 'plain.ps1')
    fs.writeFileSync(plain, '')

    try {
      await copyScriptBytes(source, destination)
      expect(fs.statSync(destination).mode).toBe(fs.statSync(plain).mode)
    } finally {
      fs.chmodSync(source, 0o644)
    }
  })

  it('never routes through fs.promises.copyFile, which fails for EFS-encrypted resources on Windows 11 Home', async () => {
    const { source, destination } = fixture('stage-msix-update.ps1')
    const copyFile = vi.spyOn(fs.promises, 'copyFile').mockRejectedValue(encryptionFailure())
    const copyFileSync = vi.spyOn(fs, 'copyFileSync').mockImplementation(() => {
      throw encryptionFailure()
    })

    await copyScriptBytes(source, destination)
    expect(copyFile).not.toHaveBeenCalled()
    expect(copyFileSync).not.toHaveBeenCalled()
    expect(fs.readFileSync(destination)).toEqual(fs.readFileSync(source))
  })
})
