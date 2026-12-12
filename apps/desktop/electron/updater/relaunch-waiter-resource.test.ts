// The sealed payload's repo snapshot has no scripts/, so the relaunch waiter
// must be shipped by the packaging config at the path main resolves.

import assert from 'node:assert/strict'
import fs from 'node:fs'
import { createRequire } from 'node:module'
import path from 'node:path'

import { expect, test } from 'vitest'

import { STAGE_MSIX_SCRIPT, stageMsixScript } from './msix-stage'
import { RELAUNCH_WAITER_SCRIPT, relaunchWaiterScript } from './relaunch-waiter'

const require: NodeJS.Require = createRequire(import.meta.url)
const desktop: string = path.resolve(import.meta.dirname, '..', '..')

test('the windows packaging config ships the relaunch waiter and MSIX stager at the resource root', () => {
  const config = require('../../electron-builder.config.cjs')
  const extra: { from: string; to: string }[] = config.win.extraResources ?? []

  for (const script of [RELAUNCH_WAITER_SCRIPT, STAGE_MSIX_SCRIPT]) {
    const shipped = extra.filter(item => item.to === script)
    assert.equal(shipped.length, 1, `win.extraResources must ship ${script}`)
    assert.ok(fs.existsSync(path.join(desktop, shipped[0].from)), `${shipped[0].from} must exist`)
  }
})

test('the waiter and MSIX stager resolve at the resources root', () => {
  const resources = path.join('app', 'resources')

  expect(relaunchWaiterScript(resources)).toBe(path.join(resources, RELAUNCH_WAITER_SCRIPT))
  expect(stageMsixScript(resources)).toBe(path.join(resources, STAGE_MSIX_SCRIPT))
})
