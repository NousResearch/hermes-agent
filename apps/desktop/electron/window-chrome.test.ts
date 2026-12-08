import assert from 'node:assert/strict'

import { test } from 'vitest'

import {
  CLASSIC_TITLEBAR_HEIGHT,
  portalShellPreferred,
  SHELL_CHOICE_KEY,
  windowButtonPosition
} from './window-chrome'

test('the redesign is on until the user rolls it back, and stays off when the release kill switch is false', () => {
  assert.equal(portalShellPreferred(null), true)
  assert.equal(portalShellPreferred({}), true)
  assert.equal(portalShellPreferred({ [SHELL_CHOICE_KEY]: 'true' }), true)
  assert.equal(portalShellPreferred({ [SHELL_CHOICE_KEY]: 'false' }), false)
  assert.equal(portalShellPreferred(null, false), false)
  assert.equal(portalShellPreferred({ [SHELL_CHOICE_KEY]: 'true' }, false), false)
})
test('shell windows follow the shell; the popped-out Browser stays classic', () => {
  assert.equal(windowButtonPosition({ kind: 'chat', portal: true }).x, 11)
  assert.equal(windowButtonPosition({ kind: 'chat', portal: false }).x, 12)
  assert.equal(windowButtonPosition({ kind: 'browser', portal: true }).x, 12)
})

test('traffic lights sit centred in the band in both shells', () => {
  for (const portal of [true, false]) {
    const { y } = windowButtonPosition({ kind: 'chat', portal })

    assert.ok(Math.abs(y + 7 - CLASSIC_TITLEBAR_HEIGHT / 2) <= 0.5)
  }
})
