// @vitest-environment node
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { buildBrowserWindowUrl } from './browser-windows'
import { buildHudWindowUrl } from './hud-url'
import { dropOldScriptCache, privilegedSchemes } from './script-cache'
import { buildInstanceWindowUrl, buildSessionWindowUrl } from './session-windows'

const rendererIndexPath = path.resolve('/opt/Hermes/resources/app.asar.unpacked/dist/index.html')

describe('compiled script is kept for the pages the app loads', () => {
  it('covers the scheme of every packaged window', () => {
    const cached = privilegedSchemes('media')
      .filter(({ privileges }) => privileges?.codeCache)
      .map(({ scheme }) => `${scheme}:`)

    const urls = [
      buildSessionWindowUrl('s1', { rendererIndexPath }),
      buildInstanceWindowUrl({ rendererIndexPath }),
      buildHudWindowUrl(null, { rendererIndexPath }),
      buildBrowserWindowUrl('t1', { rendererIndexPath })
    ]

    for (const url of urls) {
      expect(cached, url).toContain(new URL(url).protocol)
    }
  })
})

describe('old compiled script', () => {
  let dir: string

  beforeEach(() => void (dir = mkdtempSync(path.join(tmpdir(), 'script-cache-'))))
  afterEach(() => rmSync(dir, { force: true, recursive: true }))

  it('is cleared once per renderer build, and again if clearing failed', async () => {
    const index = path.join(dir, 'index.html')
    const clearCodeCaches = vi.fn(async () => undefined)
    const launch = () => dropOldScriptCache({ clearCodeCaches }, dir, index)

    writeFileSync(index, '<script src="a1.js">')
    clearCodeCaches.mockRejectedValueOnce(new Error('disk'))
    await expect(launch()).rejects.toThrow('disk')
    await launch()
    await launch()
    expect(clearCodeCaches).toHaveBeenCalledTimes(2)

    writeFileSync(index, '<script src="b2.js">')
    await launch()
    await launch()
    expect(clearCodeCaches).toHaveBeenCalledTimes(3)
  })
})
