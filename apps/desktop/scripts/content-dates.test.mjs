import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, expect, test, vi } from 'vitest'

import { setContentDates } from './content-dates.mjs'
import notarize from './notarize.mjs'

/** @type {string[]} */
const roots = []
afterEach(() => {
  for (const root of roots.splice(0)) fs.rmSync(root, { recursive: true, force: true })
})

/** An app whose files were all written at `builtAt`, as a release build leaves them. */
function buildApp(source, builtAt) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-content-dates-'))
  roots.push(root)
  const app = path.join(root, 'Hermes.app')
  const resources = path.join(app, 'Contents', 'Resources')
  fs.mkdirSync(resources, { recursive: true })
  fs.writeFileSync(path.join(resources, 'same.py'), 'SAME = 1\n')
  fs.writeFileSync(path.join(resources, 'changed.py'), source)
  fs.symlinkSync('same.py', path.join(resources, 'link.py'))
  for (const entry of [...entriesIn(app), app]) fs.lutimesSync(entry, builtAt, builtAt)
  return { app, root }
}

function entriesIn(app) {
  return fs.readdirSync(app, { recursive: true }).map(name => path.join(app, name))
}

function datesIn(app) {
  return Object.fromEntries(entriesIn(app).map(entry => [path.basename(entry), fs.lstatSync(entry).mtimeMs]))
}

// Creating a symlink on Windows needs a privilege, and no macOS app is built there.
test.skipIf(process.platform === 'win32')('two builds date the same content alike and a same-length edit apart', () => {
  const first = buildApp('VALUE = "old"\n', 1_800_000_000).app
  const second = buildApp('VALUE = "new"\n', 1_800_100_000).app
  setContentDates(first)
  setContentDates(second)

  const { 'changed.py': before, ...unchangedBefore } = datesIn(first)
  const { 'changed.py': after, ...unchangedAfter } = datesIn(second)
  expect(unchangedAfter).toEqual(unchangedBefore)
  expect(Object.keys(unchangedAfter).sort()).toEqual(['Contents', 'Resources', 'link.py', 'same.py'])
  expect(after).not.toBe(before)
  // electron-builder reuses a zip newer than the app folder.
  expect(fs.statSync(second).mtimeMs).toBe(1_800_100_000_000)
})

test.skipIf(process.platform === 'win32')('the afterSign hook dates the signed app', async () => {
  const { app, root } = buildApp('VALUE = 1\n', 1_800_000_000)
  await notarize(
    { electronPlatformName: 'darwin', appOutDir: root, packager: { appInfo: { productFilename: 'Hermes' } } },
    { env: {}, log: vi.fn() }
  )
  expect(fs.statSync(path.join(app, 'Contents', 'Resources', 'same.py')).mtimeMs).toBeLessThan(Date.UTC(2019, 0, 1))
})
