import assert from 'node:assert/strict'
import { EventEmitter } from 'node:events'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { beforeEach, test, vi } from 'vitest'

import {
  applyLoginShellPath,
  ensureLoginShellPath,
  extractSentinelPath,
  loginShellExecutable,
  mergeLoginShellPath,
  resetLoginShellPathForTests
} from './shell-path'
import { isPidAlive, posixProcessState } from './update-marker'

const START = '__HERMES_LOGIN_PATH_START__'
const END = '__HERMES_LOGIN_PATH_END__'

function fakeExecFile(outputsByFlags, { error = null, calls = [] }: any = {}) {
  return (file, args, _options, callback) => {
    calls.push({ file, args })
    const flags = args[0]
    const stdout = outputsByFlags[flags] ?? ''
    queueMicrotask(() => callback(error, stdout, ''))

    return { stdin: { end() {} } }
  }
}

beforeEach(() => {
  resetLoginShellPathForTests()
})

test('extractSentinelPath survives profile banner noise around the markers', () => {
  const stdout = `Welcome to my shell!\nmotd garbage\n${START}/opt/homebrew/bin:/usr/bin${END}trailing noise`
  assert.equal(extractSentinelPath(stdout), '/opt/homebrew/bin:/usr/bin')
})

test('extractSentinelPath uses the last start marker (echoed command lines cannot poison it)', () => {
  const stdout = `${START}poisoned-echo${END}\n${START}/real/path${END}`
  assert.equal(extractSentinelPath(stdout), '/real/path')
})

test('extractSentinelPath returns null when markers are missing or empty', () => {
  assert.equal(extractSentinelPath('no markers here'), null)
  assert.equal(extractSentinelPath(`${START}${END}`), null)
  assert.equal(extractSentinelPath(`${START}/half/open`), null)
})

test('mergeLoginShellPath puts login entries first and appends current-only entries', () => {
  const merged = mergeLoginShellPath(
    '/opt/homebrew/bin:/Users/u/.local/bin:/usr/bin:/bin',
    '/usr/bin:/bin:/launcher/only',
    { delimiter: ':' }
  )

  assert.equal(merged, '/opt/homebrew/bin:/Users/u/.local/bin:/usr/bin:/bin:/launcher/only')
})

test('loginShellExecutable honors $SHELL and falls back per platform', () => {
  assert.equal(loginShellExecutable({ SHELL: '/usr/local/bin/fish' }, 'darwin'), '/usr/local/bin/fish')
  assert.equal(loginShellExecutable({}, 'darwin'), '/bin/zsh')
  assert.equal(loginShellExecutable({}, 'linux'), '/bin/bash')
})

test('applyLoginShellPath merges the captured login PATH into the env', async () => {
  const env: any = { SHELL: '/bin/zsh', PATH: '/usr/bin:/bin' }
  const calls: any[] = []
  const execFileFn = fakeExecFile({ '-ilc': `${START}/opt/homebrew/bin:/Users/u/.cargo/bin:/usr/bin${END}` }, { calls })

  const result = await applyLoginShellPath({ env, platform: 'darwin', execFileFn })

  assert.equal(result.applied, true)
  assert.equal(env.PATH, '/opt/homebrew/bin:/Users/u/.cargo/bin:/usr/bin:/bin')
  assert.equal(calls.length, 1)
  assert.equal(calls[0].file, '/bin/zsh')
  assert.equal(calls[0].args[0], '-ilc')
})

test('applyLoginShellPath falls back to -lc when -ilc yields no sentinel (bash 3.2 swallow)', async () => {
  const env: any = { SHELL: '/bin/bash', PATH: '/usr/bin' }
  const calls: any[] = []
  const execFileFn = fakeExecFile({ '-ilc': 'swallowed', '-lc': `${START}/opt/homebrew/bin:/usr/bin${END}` }, { calls })

  const result = await applyLoginShellPath({ env, platform: 'darwin', execFileFn })

  assert.equal(result.applied, true)
  assert.deepEqual(
    calls.map(call => call.args[0]),
    ['-ilc', '-lc']
  )
  assert.equal(env.PATH, '/opt/homebrew/bin:/usr/bin')
})

test('applyLoginShellPath leaves the env untouched when resolution fails', async () => {
  const env: any = { SHELL: '/bin/zsh', PATH: '/usr/bin:/bin' }
  const execFileFn = fakeExecFile({}, { error: new Error('boom') })

  const result = await applyLoginShellPath({ env, platform: 'darwin', execFileFn })

  assert.equal(result.applied, false)
  assert.equal(result.reason, 'unresolved')
  assert.equal(env.PATH, '/usr/bin:/bin')
})

test('applyLoginShellPath reports unchanged when the login PATH adds nothing new', async () => {
  const env: any = { SHELL: '/bin/zsh', PATH: '/opt/homebrew/bin:/usr/bin' }
  const execFileFn = fakeExecFile({ '-ilc': `${START}/opt/homebrew/bin:/usr/bin${END}` })

  const result = await applyLoginShellPath({ env, platform: 'darwin', execFileFn })

  assert.equal(result.applied, false)
  assert.equal(result.reason, 'unchanged')
  assert.equal(env.PATH, '/opt/homebrew/bin:/usr/bin')
})

test('applyLoginShellPath is a no-op on Windows', async () => {
  const env: any = { Path: 'C:\\Windows\\System32' }
  const result = await applyLoginShellPath({ env, platform: 'win32' })

  assert.equal(result.applied, false)
  assert.equal(result.reason, 'win32')
  assert.equal(env.Path, 'C:\\Windows\\System32')
})

test('ensureLoginShellPath is single-flight — concurrent callers share one shell probe', async () => {
  const env: any = { SHELL: '/bin/zsh', PATH: '/usr/bin' }
  const calls: any[] = []
  const execFileFn = fakeExecFile({ '-ilc': `${START}/opt/homebrew/bin:/usr/bin${END}` }, { calls })

  const [first, second] = await Promise.all([
    ensureLoginShellPath({ env, platform: 'darwin', execFileFn }),
    ensureLoginShellPath({ env, platform: 'darwin', execFileFn })
  ])

  assert.equal(first.applied, true)
  assert.equal(second.applied, true)
  assert.equal(calls.length, 1)
  assert.equal(env.PATH, '/opt/homebrew/bin:/usr/bin')
})

test('applyLoginShellPath kills the probe child and force-settles when its callback does not fire', async () => {
  const env: any = { SHELL: '/bin/zsh', PATH: '/usr/bin' }
  const kills: string[] = []

  const execFileFn = () => ({
    stdin: { end() {} },
    kill(signal) {
      kills.push(signal)

      return true
    }
  })

  const start = Date.now()
  const result = await applyLoginShellPath({ env, platform: 'linux', execFileFn, timeoutMs: 20 })
  const elapsed = Date.now() - start

  assert.equal(result.applied, false)
  assert.equal(result.reason, 'unresolved')
  assert.deepEqual(kills, ['SIGKILL', 'SIGKILL'])
  assert.ok(elapsed < 4000, `expected the probe to force-settle well under the test timeout, took ${elapsed}ms`)
})

test('applyLoginShellPath keeps a sentinel already printed when the hard timer force-settles', async () => {
  const env: any = { SHELL: '/bin/zsh', PATH: '/usr/bin' }
  // Simulates a probe whose shell already wrote the sentinel before a
  // daemon-holding descendant wedges the pipe: execFile's callback never
  // fires, but the stdout stream itself did emit the data.
  const stdout = new EventEmitter()
  const execFileFn = () => ({ pid: 424243, stdin: { end() {} }, stdout })

  const resultPromise = applyLoginShellPath({ env, platform: 'linux', execFileFn, timeoutMs: 20 })
  stdout.emit('data', `${START}/opt/homebrew/bin:/usr/bin${END}`)

  const result = await resultPromise

  assert.equal(result.applied, true)
  assert.equal(env.PATH, '/opt/homebrew/bin:/usr/bin')
})

test('ensureLoginShellPath never rejects', async () => {
  const execFileFn = () => {
    throw new Error('spawn EACCES')
  }

  const result = await ensureLoginShellPath({ env: { SHELL: '/bin/zsh' }, platform: 'darwin', execFileFn })
  assert.equal(result.applied, false)
})

// A real shell running `profile`, as a script of its own so the machine's /etc/profile has no say. The limits are
// far above what a loaded runner needs to start it.
async function probeWithProfile(profile: string, timeoutMs: number) {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-login-probe-'))
  const pidFile = path.join(home, 'probe.pids')
  const shell = path.join(home, 'shell')
  // `$$` is the shell, `$!` what its profile left running; an `s` in `ps -o stat=` marks the leader of a session.
  fs.writeFileSync(shell, `#!/bin/sh\nsleep 60 & echo "$$ $! $(ps -o stat= -p $$)" > "${pidFile}"; ${profile}\n`, {
    mode: 0o755
  })

  try {
    const env = { HOME: home, PATH: '/usr/bin:/bin', SHELL: shell }
    const result = await applyLoginShellPath({ env, platform: 'linux', timeoutMs })
    const [, jobPid, shellState] = fs.readFileSync(pidFile, 'utf8').trim().split(/\s+/)

    return { jobPid: Number(jobPid), result, shellState }
  } finally {
    fs.rmSync(home, { force: true, recursive: true })
  }
}

// A killed job its new parent has not collected yet still answers signal 0.
const isRunning = pid => isPidAlive(pid) && !String(posixProcessState(pid)).startsWith('Z')

test.skipIf(process.platform === 'win32')(
  'a hung or flooding profile is stopped with everything it started, in a session of its own',
  async () => {
    const hung = await probeWithProfile('wait', 3000)

    assert.equal(hung.result.applied, false)
    assert.match(hung.shellState, /s/, 'the probe shell leads its own session')
    await vi.waitFor(() => assert.equal(isRunning(hung.jobPid), false), { timeout: 5000 })

    // Endless output: only the ceiling can end this one before the test itself times out.
    const flooding = await probeWithProfile(`echo '${START}/from/profile${END}'; yes`, 600_000)

    assert.equal(flooding.result.path, '/from/profile:/usr/bin:/bin')
    await vi.waitFor(() => assert.equal(isRunning(flooding.jobPid), false), { timeout: 5000 })
  },
  40_000
)

test.skipIf(process.platform === 'win32')(
  'a program a finished profile left running is not stopped',
  async () => {
    const { jobPid, result } = await probeWithProfile(`echo '${START}/from/profile${END}'; exit 0`, 3000)

    try {
      assert.equal(result.applied, true)
      assert.equal(isRunning(jobPid), true)
    } finally {
      process.kill(jobPid, 'SIGKILL')
    }
  },
  40_000
)
