import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

import { test } from 'vitest'

import { bundleElectronMain } from '../scripts/bundle-electron-main.mjs'

const here = path.dirname(fileURLToPath(import.meta.url))
const repoRoot = path.resolve(here, '../../..')

test('OAuth callback fonts emit into a lazy chunk instead of the eager main bundle', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-cb-fonts-'))
  const stamp = path.join(tmp, 'stamp.json')
  const out = path.join(tmp, 'out')

  fs.writeFileSync(
    stamp,
    JSON.stringify({
      schemaVersion: 1,
      payload: 'bootstrap',
      updateMechanism: 'self',
      builtAt: '2026-01-01T00:00:00.000Z'
    })
  )

  try {
    await bundleElectronMain({ source: repoRoot, out, stamp })
    const files = fs.readdirSync(out)
    const mainChunk = files.find(name => name.startsWith('electron-chunk-main-') && name.endsWith('.mjs'))
    const fontsChunk = files.find(name => name.startsWith('electron-chunk-callback-fonts-') && name.endsWith('.mjs'))

    assert.ok(mainChunk, 'expected electron-chunk-main-*.mjs')
    assert.ok(fontsChunk, 'expected lazy electron-chunk-callback-fonts-*.mjs')

    const mainText = fs.readFileSync(path.join(out, mainChunk), 'utf8')
    const fontsText = fs.readFileSync(path.join(out, fontsChunk), 'utf8')

    assert.equal(mainText.includes('data:font/ttf;base64,'), false)
    assert.equal(fontsText.includes('font-family: "Oswald"'), true)
    assert.equal(fontsText.includes('font-family: "Mona Sans"'), true)
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})
