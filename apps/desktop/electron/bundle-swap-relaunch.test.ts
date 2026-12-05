import assert from 'node:assert/strict'

import { test } from 'vitest'

import {
  buildBundleSwapRelaunchArgs,
  chromeSandboxPath,
  sandboxHelperIsSetuidRoot,
  usernsSandboxAvailable
} from './bundle-swap-relaunch'

const SANDBOXED_ARGV = ['--ozone-platform=wayland', 'hermes://session/abc']
const SETUID_HELPER = { uid: 0, mode: 0o104755, isFile: true }
const USER_HELPER = { uid: 1000, mode: 0o100755, isFile: true }

function decide(overrides: Parameters<typeof buildBundleSwapRelaunchArgs>[1] = {}) {
  return buildBundleSwapRelaunchArgs(SANDBOXED_ARGV, {
    platform: 'linux',
    env: {},
    executable: '/opt/hermes/hermes',
    statHelper: () => USER_HELPER,
    usernsSandboxAvailable: () => false,
    ...overrides
  })
}

test('a setuid-root helper keeps the relaunch sandboxed with argv untouched', () => {
  const decision = decide({ statHelper: () => SETUID_HELPER })

  assert.deepEqual(decision.args, SANDBOXED_ARGV)
  assert.equal(decision.lane, 'setuid-helper')
  assert.equal(decision.droppedSandbox, false)
})

test('a non-setuid helper plus a working userns probe keeps the sandbox (post-update state)', () => {
  // The exact state this exists for: the rebuild leaves chrome-sandbox owned by the user, so the
  // setuid rung cannot back the sandbox — the user-namespace lane must, as the launcher does.
  const decision = decide({ usernsSandboxAvailable: () => true })

  assert.deepEqual(decision.args, [...SANDBOXED_ARGV, '--disable-setuid-sandbox'])
  assert.equal(decision.lane, 'userns')
  assert.equal(decision.droppedSandbox, false)
  assert.ok(!decision.args.includes('--no-sandbox'))
})

test('a missing helper is the same as a non-setuid one', () => {
  const decision = decide({ statHelper: () => null, usernsSandboxAvailable: () => true })

  assert.ok(decision.args.includes('--disable-setuid-sandbox'))
  assert.ok(!decision.args.includes('--no-sandbox'))
})

test('neither a setuid helper nor a userns probe drops the sandbox, exactly once, and says so', () => {
  const decision = decide()

  assert.deepEqual(decision.args, [...SANDBOXED_ARGV, '--no-sandbox'])
  assert.equal(decision.lane, 'no-sandbox')
  assert.equal(decision.droppedSandbox, true)
  assert.equal(decision.args.filter(arg => arg === '--no-sandbox').length, 1)
})

test('an unsandboxed parent stays unsandboxed without gaining a duplicate flag', () => {
  const argv = [...SANDBOXED_ARGV, '--no-sandbox']
  const decision = buildBundleSwapRelaunchArgs(argv, {
    platform: 'linux',
    env: {},
    executable: '/opt/hermes/hermes',
    statHelper: () => SETUID_HELPER,
    usernsSandboxAvailable: () => true
  })

  assert.deepEqual(decision.args, argv)
  assert.equal(decision.lane, 'inherited-off')
  assert.equal(decision.droppedSandbox, false)
})

test('ELECTRON_DISABLE_SANDBOX in the environment means the parent is already unsandboxed', () => {
  const decision = decide({ env: { ELECTRON_DISABLE_SANDBOX: '1' } })

  assert.deepEqual(decision.args, SANDBOXED_ARGV)
  assert.equal(decision.lane, 'inherited-off')
})

test('a parent already on the userns lane keeps its flag and does not add another', () => {
  const argv = [...SANDBOXED_ARGV, '--disable-setuid-sandbox']
  const decision = buildBundleSwapRelaunchArgs(argv, {
    platform: 'linux',
    env: {},
    executable: '/opt/hermes/hermes',
    statHelper: () => USER_HELPER,
    usernsSandboxAvailable: () => true
  })

  assert.deepEqual(decision.args, argv)
  assert.equal(decision.lane, 'userns')
  assert.equal(decision.droppedSandbox, false)
})

test('non-Linux relaunches are left alone', () => {
  for (const platform of ['darwin', 'win32']) {
    const decision = decide({ platform, usernsSandboxAvailable: () => true })

    assert.deepEqual(decision.args, SANDBOXED_ARGV)
    assert.equal(decision.lane, 'not-linux')
    assert.equal(decision.droppedSandbox, false)
  }
})

test('the decision is idempotent — a second pass neither duplicates nor strips flags', () => {
  const first = decide({ usernsSandboxAvailable: () => true })
  const second = buildBundleSwapRelaunchArgs(first.args, {
    platform: 'linux',
    env: {},
    executable: '/opt/hermes/hermes',
    statHelper: () => USER_HELPER,
    usernsSandboxAvailable: () => true
  })

  assert.deepEqual(second.args, first.args)
})

test('sandboxHelperIsSetuidRoot requires a regular root-owned file with the setuid bit', () => {
  assert.equal(sandboxHelperIsSetuidRoot(SETUID_HELPER), true)
  assert.equal(sandboxHelperIsSetuidRoot(USER_HELPER), false)
  assert.equal(sandboxHelperIsSetuidRoot({ uid: 0, mode: 0o100755, isFile: true }), false)
  assert.equal(sandboxHelperIsSetuidRoot({ uid: 0, mode: 0o104755, isFile: false }), false)
  assert.equal(sandboxHelperIsSetuidRoot(null), false)
})

test('chromeSandboxPath sits next to the executable the relaunch starts', () => {
  assert.equal(chromeSandboxPath('/opt/hermes/hermes'), '/opt/hermes/chrome-sandbox')
})

test('usernsSandboxAvailable fails closed when the probe cannot run', () => {
  assert.equal(usernsSandboxAvailable(() => ({ status: 0 }) as never), true)
  assert.equal(usernsSandboxAvailable(() => ({ status: 1 }) as never), false)
  assert.equal(usernsSandboxAvailable(() => ({ status: null }) as never), false)
  assert.equal(
    usernsSandboxAvailable(() => {
      throw new Error('ENOENT')
    }),
    false
  )
})
