import assert from 'node:assert/strict'

import { test } from 'vitest'

import { buildDesktopBackendEnv } from './backend-env'
import { resolveMainHermesHome } from './main-hermes-home'

/**
 * The Desktop main process resolves its home from the Windows user environment
 * (HKCU\Environment) when the launching process did not carry HERMES_HOME —
 * a Start-menu or desktop-shortcut launch inherits Explorer's environment
 * snapshot, which predates the variable.
 *
 * That resolved home used to live only in a local const, so every child
 * spawned with `{ ...process.env }` (notably the backend-resolution probes in
 * `updater-process.ts` / `source-backend.ts`) inherited whatever the launching
 * process happened to have. Without HERMES_HOME the store launcher pins the
 * platform default root (%LOCALAPPDATA%\hermes on Windows), finds no committed
 * dependency environment there, and exits 1 — which `source-backend.ts` reads as
 * a definitive "no usable install", so the app lands on the first-run setup
 * card instead of starting the healthy local install.
 */
test('the resolved home is exported to the environment every child inherits', () => {
  const original = process.env.HERMES_HOME

  try {
    delete process.env.HERMES_HOME

    const resolved = resolveMainHermesHome('/home/tester')

    assert.equal(
      process.env.HERMES_HOME,
      resolved,
      'children must inherit the app’s own resolution of the home'
    )
    assert.ok(resolved, 'the app resolved a home')
  } finally {
    if (original === undefined) {
      delete process.env.HERMES_HOME
    } else {
      process.env.HERMES_HOME = original
    }
  }
})

test('an explicit HERMES_HOME in the environment wins over the platform default', () => {
  const original = process.env.HERMES_HOME

  try {
    process.env.HERMES_HOME = '/explicit/home'

    resolveMainHermesHome('/home/tester')

    assert.equal(process.env.HERMES_HOME, '/explicit/home', 'an explicit home is not overwritten')
  } finally {
    if (original === undefined) {
      delete process.env.HERMES_HOME
    } else {
      process.env.HERMES_HOME = original
    }
  }
})

test('the backend env carries the resolved home to the spawned backend', () => {
  const env = buildDesktopBackendEnv({
    currentEnv: { PATH: '/usr/bin', HERMES_HOME: '/resolved/home' },
    platform: 'linux'
  })

  assert.equal(env.HERMES_HOME, '/resolved/home', 'the backend child agrees with the app’s home')
})
