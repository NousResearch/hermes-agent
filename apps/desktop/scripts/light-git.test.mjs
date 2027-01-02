import { createHash } from 'node:crypto'
import fs from 'node:fs'
import { createRequire } from 'node:module'
import os from 'node:os'
import path from 'node:path'

import { afterEach, expect, test, vi } from 'vitest'

import { assertLightGit } from './before-build.mjs'

const require = createRequire(import.meta.url)
const CONFIG = ['../electron-builder.config.cjs', '../product-identity.cjs'].map(file => require.resolve(file))
const root = fs.mkdtempSync(path.join(os.tmpdir(), 'light-git-'))
const forget = () => CONFIG.forEach(file => delete require.cache[file])

afterEach(() => {
  vi.unstubAllEnvs()
  forget()
  fs.rmSync(root, { force: true, recursive: true })
})

/** @param {string} variant */
function windowsResources(variant) {
  vi.stubEnv('HERMES_DESKTOP_VARIANT', variant)
  forget()
  return require(CONFIG[0]).win.extraResources.map((/** @type {{ to: string }} */ entry) => entry.to)
}

test('only Light for Windows ships Git, and never a missing or different package', () => {
  expect(windowsResources('light')).toContain('portable-git.sfx')
  expect(windowsResources('')).not.toContain('portable-git.sfx')

  const desktop = path.join(root, 'apps/desktop')
  const file = path.join(desktop, 'build/portable-git.sfx')
  const sha256 = createHash('sha256').update('pinned').digest('hex')
  fs.mkdirSync(path.dirname(file), { recursive: true })
  fs.mkdirSync(path.join(root, 'pm'))
  fs.writeFileSync(
    path.join(root, 'pm/lock.json'),
    JSON.stringify({ packages: { git: { artifacts: { 'win32-arm64': { sha256 } } } } })
  )
  expect(() => assertLightGit(desktop, 'win32-arm64')).toThrow(/pinned Git/)
  fs.writeFileSync(file, 'signed again')
  expect(() => assertLightGit(desktop, 'win32-arm64')).toThrow(/pinned Git/)
  fs.writeFileSync(file, 'pinned')
  expect(() => assertLightGit(desktop, 'win32-arm64')).not.toThrow()
})
