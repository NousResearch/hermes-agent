import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { pathToFileURL } from 'node:url'

import { afterEach, beforeEach, expect, it } from 'vitest'

import {
  type MacBundleHost,
  prepareMacBundleSwap,
  removeReplacedMacBundles,
  resetShipItAttempts
} from './mac-bundle-swap'

// Real codesign and real renames, so macOS only.
const ID = `com.example.hermes-swap-${process.pid}`
let home: string
let host: MacBundleHost
let staged: string

function makeApp(app: string, version: string): void {
  fs.mkdirSync(path.join(app, 'Contents', 'MacOS'), { recursive: true })
  fs.copyFileSync('/bin/echo', path.join(app, 'Contents', 'MacOS', 'app'))
  fs.writeFileSync(
    path.join(app, 'Contents', 'Info.plist'),
    `<?xml version="1.0"?><plist version="1.0"><dict><key>CFBundleIdentifier</key><string>${ID}</string>` +
      `<key>CFBundleExecutable</key><string>app</string><key>CFBundleVersion</key><string>${version}</string></dict></plist>`
  )
  execFileSync('/usr/bin/codesign', ['-f', '-s', '-', `-r=designated => identifier "${ID}"`, app], { stdio: 'pipe' })
}

const versionAt = (app: string): string =>
  /CFBundleVersion<\/key><string>([^<]+)/.exec(fs.readFileSync(path.join(app, 'Contents', 'Info.plist'), 'utf8'))![1]!

beforeEach(() => {
  if (process.platform !== 'darwin') {
    return
  }

  home = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'mac-swap-')))
  const caches = path.join(home, 'Library', 'Caches', `${ID}.ShipIt`)
  const bundlePath = path.join(home, 'Applications', 'Hermes.app')
  staged = path.join(caches, 'update.abc', 'Hermes.app')
  makeApp(bundlePath, 'old')
  makeApp(staged, 'new')
  fs.writeFileSync(
    path.join(caches, 'ShipItState.plist'),
    JSON.stringify({ updateBundleURL: pathToFileURL(staged).href, targetBundleURL: pathToFileURL(bundlePath).href })
  )
  host = { bundlePath, systemVersion: '27.0.1', home, log: () => undefined }
})

afterEach(() => home && fs.rmSync(home, { recursive: true, force: true }))

it.skipIf(process.platform !== 'darwin')('the verified update replaces the app before it quits', async () => {
  const swap = await prepareMacBundleSwap(host)
  expect(versionAt(host.bundlePath)).toBe('old')
  expect(await swap?.commit()).toBe(true)
  expect(versionAt(host.bundlePath)).toBe('new')
  // ShipIt skips the install and reopens the app only when its staged copy is gone.
  expect(fs.existsSync(staged)).toBe(false)

  await removeReplacedMacBundles(host)
  expect(fs.readdirSync(path.join(home, 'Library', 'Caches', `${ID}.ShipIt`)).sort()).toEqual([
    'ShipItState.plist',
    'update.abc'
  ])
})

it.skipIf(process.platform !== 'darwin')(
  'an update that cannot be exchanged or does not verify keeps the app',
  async () => {
    // macOS refuses the exchange: ShipIt gets its staged copy back.
    const swap = await prepareMacBundleSwap(host)
    execFileSync('/usr/bin/chflags', ['uchg', host.bundlePath])

    try {
      expect(await swap?.commit()).toBe(false)
    } finally {
      execFileSync('/usr/bin/chflags', ['nouchg', host.bundlePath])
    }

    expect(versionAt(host.bundlePath)).toBe('old')
    expect(versionAt(staged)).toBe('new')

    fs.appendFileSync(path.join(staged, 'Contents', 'MacOS', 'app'), 'tampered')
    await expect(prepareMacBundleSwap(host)).rejects.toThrow('did not pass its signature check')
    expect(versionAt(host.bundlePath)).toBe('old')
    // ShipIt must not find it either.
    expect(fs.existsSync(staged)).toBe(false)
  }
)

it.skipIf(process.platform !== 'darwin')('a new update starts with a full set of install attempts', async () => {
  const count = [`${ID}.ShipIt`, 'SQRLShipItInstallationAttempts']
  execFileSync('/usr/bin/defaults', ['-currentHost', 'write', ...count, '-int', '3'])
  await resetShipItAttempts(host)
  expect(() => execFileSync('/usr/bin/defaults', ['-currentHost', 'read', ...count], { stdio: 'pipe' })).toThrow()
  // Nothing recorded is the usual case.
  await expect(resetShipItAttempts(host)).resolves.toBeUndefined()
})
