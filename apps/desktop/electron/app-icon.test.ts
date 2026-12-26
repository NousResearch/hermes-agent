import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { test, vi } from 'vitest'

// The shipped probe decodes through Electron's own decoder; this stub lets the
// tests count how often a resolver asks it to read the file.
const electron = vi.hoisted(() => ({
  createFromPath: vi.fn((): { isEmpty: () => boolean; id?: string } => ({ isEmpty: () => false }))
}))

vi.mock('electron', () => ({ nativeImage: electron }))

import { appIconCandidates, createAppIconResolver, decodingFileProbe, resolveAppIcon, shouldOverrideDockIcon } from './app-icon'

// Regression: a packaged app.asar can contain a TRUNCATED apple-touch-icon.png
// (interrupted electron-builder run, partial copy). Electron's
// BrowserWindow({ icon }) / app.dock.setIcon() decode synchronously and THROW
// on undecodable bytes, which killed the main process inside createWindow()
// and took the app down mid-session. Icon resolution must fail soft: skip a
// candidate that exists but does not decode, exactly like a missing one.

test('resolveAppIcon skips an existing but undecodable candidate', () => {
  // First candidate "exists" (probe says true) but does not decode; second
  // decodes. The resolver must return the second, not the first.
  const probe = (p: string) => p !== '/packaged/app.asar/public/apple-touch-icon.png'

  const picked = resolveAppIcon(
    ['/packaged/app.asar/public/apple-touch-icon.png', '/packaged/app.asar/dist/apple-touch-icon.png'],
    probe
  )

  assert.equal(picked, '/packaged/app.asar/dist/apple-touch-icon.png')
})

test('resolveAppIcon returns undefined when every candidate fails the probe', () => {
  const picked = resolveAppIcon(['/a.png', '/b.ico'], () => false)
  assert.equal(picked, undefined)
})

test('resolveAppIcon returns the first candidate that passes the probe', () => {
  const picked = resolveAppIcon(['/a.png', '/b.png'], () => true)
  assert.equal(picked, '/a.png')
})

test('decodingFileProbe rejects a missing file', () => {
  const missing = path.join(os.tmpdir(), `hermes-icon-missing-${process.pid}.png`)
  assert.equal(decodingFileProbe(missing), false)
})

test('decodingFileProbe rejects a directory', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-icon-dir-'))

  try {
    assert.equal(decodingFileProbe(dir), false)
  } finally {
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

// #96857: on a packaged build every path inside app.asar is stat'ed through Electron's asar
// fs.Stats shim, which emits Node's DEP0180 ("fs.Stats constructor is deprecated") on every launch.
// A packaged tree always has real on-disk icons (dist/** is asarUnpack'ed; extraResources copies
// icon.ico to resources/), so resolving the ladder must never probe inside the archive, even though
// the packed copies exist too.
test('resolving a packaged icon never probes a path inside app.asar', () => {
  const resources = path.join('/opt', 'Hermes', 'resources')
  const appRoot = path.join(resources, 'app.asar')
  const unpackedPathFor = (p: string) => p.replace(/app\.asar(?=$|[\\/])/, 'app.asar.unpacked')
  const unpackedIcon = path.join(unpackedPathFor(appRoot), 'dist', 'apple-touch-icon.png')

  const resourcesIco = path.join(resources, 'icon.ico')

  // package.json build: files (packed) + asarUnpack dist/** + extraResources icon.ico.
  const shipped = new Set([
    resourcesIco,
    path.join(appRoot, 'assets', 'icon.ico'),
    path.join(appRoot, 'public', 'apple-touch-icon.png'),
    path.join(appRoot, 'dist', 'apple-touch-icon.png'),
    unpackedIcon
  ])

  for (const isWindows of [false, true]) {
    const probed: string[] = []

    const picked = resolveAppIcon(
      appIconCandidates({ isWindows, appRoot, resourcesPath: resources, unpackedPathFor }),
      p => {
        probed.push(p)

        return shipped.has(p)
      }
    )

    assert.equal(picked, isWindows ? resourcesIco : unpackedIcon)
    assert.deepEqual(
      probed.filter(p => p.startsWith(appRoot + path.sep)),
      [],
      `isWindows=${isWindows}`
    )
  }
})

// #73195: a runtime app.dock.setIcon(png) replaces the bundle's icon for the
// life of the process, so macOS 26 cannot apply the Clear/Tinted Liquid Glass
// styles to it. A packaged .app already carries the Hermes icon; only dev runs
// (the stock Electron bundle) need the runtime override.
test('shouldOverrideDockIcon leaves a packaged macOS app on its bundle icon', () => {
  assert.equal(shouldOverrideDockIcon({ platform: 'darwin', isPackaged: true }), false)
})

test('shouldOverrideDockIcon still brands the dock in a macOS dev run', () => {
  assert.equal(shouldOverrideDockIcon({ platform: 'darwin', isPackaged: false }), true)
})

test('shouldOverrideDockIcon never applies off macOS (there is no dock)', () => {
  for (const platform of ['win32', 'linux'] as const) {
    assert.equal(shouldOverrideDockIcon({ platform, isPackaged: false }), false)
    assert.equal(shouldOverrideDockIcon({ platform, isPackaged: true }), false)
  }
})

// Every window used to decode the same PNG synchronously inside
// `new BrowserWindow({ icon: path })`. One resolver per process decodes once and
// every later window reuses the NativeImage.
test('createAppIconResolver decodes the resolved path once across windows', () => {
  let probes = 0
  let decodes = 0
  const icons = createAppIconResolver(
    ['/packaged/undecodable.png', '/packaged/dist/apple-touch-icon.png'],
    candidate => {
      probes += 1

      return candidate === '/packaged/dist/apple-touch-icon.png'
    },
    candidate => {
      decodes += 1

      return { file: candidate } as never
    }
  )

  const first = icons.image()

  assert.deepEqual(first, { file: '/packaged/dist/apple-touch-icon.png' })
  assert.equal(icons.image(), first)
  assert.equal(icons.image(), first)
  assert.equal(decodes, 1)
  // The ladder is probed once too: the second window does no work at all.
  assert.equal(probes, 2)
})

test('createAppIconResolver keeps the path API and skips decoding until an image is asked for', () => {
  let decodes = 0
  const icons = createAppIconResolver(
    ['/a.png'],
    () => true,
    candidate => {
      decodes += 1

      return { file: candidate } as never
    }
  )

  assert.equal(icons.path(), '/a.png')
  assert.equal(decodes, 0)
  assert.equal(icons.path(), '/a.png')
  assert.equal(decodes, 0)
})

test('createAppIconResolver decodes nothing when every candidate fails', () => {
  let decodes = 0
  const icons = createAppIconResolver(['/a.png'], () => false, () => {
    decodes += 1

    return {} as never
  })

  assert.equal(icons.image(), undefined)
  assert.equal(decodes, 0)
})

// The default probe decodes the candidate to prove it is a real image. The
// resolver must reuse that decode for the first window instead of calling
// `createFromPath` a second time on first use.
test('createAppIconResolver decodes once with the shipped probe', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-icon-once-'))
  const iconFile = path.join(dir, 'apple-touch-icon.png')

  try {
    fs.writeFileSync(iconFile, 'png-bytes')
    const decodedImage = { isEmpty: () => false, id: 'decoded' }

    electron.createFromPath.mockClear()
    electron.createFromPath.mockReturnValue(decodedImage)

    const icons = createAppIconResolver([iconFile])
    const first = icons.image()

    assert.equal(icons.image(), decodedImage)
    assert.equal(icons.image(), first)
    assert.equal(electron.createFromPath.mock.calls.length, 1)
  } finally {
    fs.rmSync(dir, { recursive: true, force: true })
  }
})
