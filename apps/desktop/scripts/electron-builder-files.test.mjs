import { createRequire } from 'node:module'
import path from 'node:path'

import { expect, test } from 'vitest'

const require = createRequire(import.meta.url)
const desktopRoot = path.resolve(import.meta.dirname, '..')
const config = require(path.join(desktopRoot, 'electron-builder.config.cjs'))

test('electron-builder files omits duplicate public/** and build-time assets/** from app.asar', () => {
  const files = config.files

  expect(files).toContain('dist/**')
  expect(files).toContain('package.json')
  expect(files).not.toContain('public/**')
  expect(files).not.toContain('assets/**')
  expect(config.extraResources).toContainEqual({ from: 'assets/icon.ico', to: 'icon.ico' })
})
