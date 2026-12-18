import assert from 'node:assert/strict'

import { test } from 'vitest'

import {
  decodeClipboardImageBase64,
  encodePowerShellCommand,
  readWslWindowsClipboardImage
} from './wsl-clipboard-image'
import { WSL_CLIPBOARD_IMAGE_SCRIPT } from './wsl-clipboard-script'

const PNG_SIGNATURE = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])

function fakePngBuffer(extraBytes = 16) {
  return Buffer.concat([PNG_SIGNATURE, Buffer.alloc(extraBytes, 0x42)])
}

test('encodePowerShellCommand preserves the clipboard script through UTF-16LE base64', () => {
  const encoded = encodePowerShellCommand(WSL_CLIPBOARD_IMAGE_SCRIPT)
  const roundTripped = Buffer.from(encoded, 'base64').toString('utf16le')
  assert.equal(roundTripped, WSL_CLIPBOARD_IMAGE_SCRIPT)
})

test('decodeClipboardImageBase64 returns a Buffer for valid PNG base64', () => {
  const png = fakePngBuffer()
  const decoded = decodeClipboardImageBase64(png.toString('base64'))
  assert.ok(Buffer.isBuffer(decoded))
  assert.ok(decoded.equals(png))
})

test('decodeClipboardImageBase64 trims surrounding whitespace before decoding', () => {
  const png = fakePngBuffer()
  const decoded = decodeClipboardImageBase64(`\n  ${png.toString('base64')}  \r\n`)
  assert.ok(decoded && decoded.equals(png))
})

test('decodeClipboardImageBase64 returns null for empty / whitespace input', () => {
  assert.equal(decodeClipboardImageBase64(''), null)
  assert.equal(decodeClipboardImageBase64('   \n  '), null)
  assert.equal(decodeClipboardImageBase64(null), null)
  assert.equal(decodeClipboardImageBase64(undefined), null)
})

test('decodeClipboardImageBase64 rejects base64 without a PNG signature', () => {
  // Valid base64, but the decoded bytes are not a PNG.
  const notPng = Buffer.from('this is not a png at all').toString('base64')
  assert.equal(decodeClipboardImageBase64(notPng), null)
})

test('readWslWindowsClipboardImage decodes the first candidate that returns a PNG', async () => {
  const png = fakePngBuffer()
  const calls: Array<{ cmd: string; args: string[] }> = []

  const exec = async (cmd: string, args: string[]) => {
    calls.push({ cmd, args })

    return { stdout: png.toString('base64') }
  }

  const result = await readWslWindowsClipboardImage({ exec, candidates: ['powershell.exe'] })
  assert.ok(result && result.equals(png))
  assert.equal(calls.length, 1)
  assert.equal(calls[0].cmd, 'powershell.exe')
  // -STA is mandatory for System.Windows.Forms.Clipboard.
  assert.deepEqual(calls[0].args.slice(0, -1), [
    '-NoProfile',
    '-NonInteractive',
    '-STA',
    '-ExecutionPolicy',
    'Bypass',
    '-EncodedCommand'
  ])
  assert.equal(Buffer.from(calls[0].args.at(-1)!, 'base64').toString('utf16le'), WSL_CLIPBOARD_IMAGE_SCRIPT)
})

test('readWslWindowsClipboardImage returns null and stops when stdout is empty (no image)', async () => {
  let count = 0

  const exec = async () => {
    count += 1

    return { stdout: '' }
  }

  const pending = readWslWindowsClipboardImage({
    exec,
    candidates: ['powershell.exe', '/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe']
  })

  const result = await pending
  assert.equal(result, null)
  // Empty stdout means "no image on the clipboard" — don't probe further candidates.
  assert.equal(count, 1)
})

test('readWslWindowsClipboardImage falls through to the next candidate when one throws', async () => {
  const png = fakePngBuffer()
  const seen: string[] = []

  const exec = async (cmd: string) => {
    seen.push(cmd)

    if (cmd === 'powershell.exe') {
      throw Object.assign(new Error('not found'), { code: 'ENOENT' })
    }

    return { stdout: png.toString('base64') }
  }

  const pending = readWslWindowsClipboardImage({
    exec,
    candidates: ['powershell.exe', '/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe']
  })

  assert.equal(seen.length, 1)
  const result = await pending
  assert.deepEqual(seen, ['powershell.exe', '/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe'])
  assert.ok(result && result.equals(png))
})

test('readWslWindowsClipboardImage returns null when every candidate throws', async () => {
  const exec = () => {
    throw new Error('boom')
  }

  const result = await readWslWindowsClipboardImage({ exec, candidates: ['a', 'b'] })
  assert.equal(result, null)
})
