import assert from 'node:assert/strict'
import { type SpawnOptions, spawnSync } from 'node:child_process'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'

import { test, vi } from 'vitest'

import {
  collectRelaunchArgs,
  describeUpdaterHandoffFailure,
  LAUNCHER_ROOT_MISS_TTL_MS,
  launcherInstallDirectory,
  launcherInstallRoot,
  MARKER_SELF_ADOPT_EPOCH_MS,
  observeUpdaterHandoff,
  resolvePosixScriptHandoff,
  resolveStagedUpdaterBinary,
  resolveUpdateScriptHandoff,
  sandboxFallbackFromEnv,
  spawnUpdaterProcess,
  stagedUpdaterSupportsPrewrittenMarker,
  wrapHandoffForDetachedConsole
} from './updater-process'

const DAY_MS = 24 * 60 * 60 * 1000

test('stagedUpdaterSupportsPrewrittenMarker rejects installers predating the self-adopt fix', () => {
  // The real-world trap: an installer staged at first install months ago, never
  // refreshed because copy_self_to_hermes_home no-ops during --update.
  assert.equal(
    stagedUpdaterSupportsPrewrittenMarker('C:\\Hermes\\hermes-setup.exe', {
      stagedMtimeMs: () => MARKER_SELF_ADOPT_EPOCH_MS - 60 * DAY_MS
    }),
    false
  )
})

test('stagedUpdaterSupportsPrewrittenMarker accepts installers from the fix onward', () => {
  assert.equal(
    stagedUpdaterSupportsPrewrittenMarker('C:\\Hermes\\hermes-setup.exe', {
      stagedMtimeMs: () => MARKER_SELF_ADOPT_EPOCH_MS
    }),
    true
  )
  assert.equal(
    stagedUpdaterSupportsPrewrittenMarker('C:\\Hermes\\hermes-setup.exe', {
      stagedMtimeMs: () => MARKER_SELF_ADOPT_EPOCH_MS + 30 * DAY_MS
    }),
    true
  )
})

test('stagedUpdaterSupportsPrewrittenMarker treats an unreadable mtime as unsupported', () => {
  // Bias toward the path that can always make progress: a skipped pre-write
  // loses anti-respawn hardening, a wedged updater can never update again.
  assert.equal(
    stagedUpdaterSupportsPrewrittenMarker('C:\\Hermes\\hermes-setup.exe', {
      stagedMtimeMs: () => null
    }),
    false
  )
})

test('resolveStagedUpdaterBinary still returns a stale staged updater on Windows', () => {
  // Staleness gates only the marker PRE-WRITE, never the hand-off itself:
  // the stale binary is the only updater these users have, and it works fine
  // once it is allowed to write its own claim.
  assert.equal(
    resolveStagedUpdaterBinary('C:\\Hermes', {
      fileExists: () => true,
      isWindows: true,
      stagedMtimeMs: () => MARKER_SELF_ADOPT_EPOCH_MS - 60 * DAY_MS
    }),
    path.join('C:\\Hermes', 'hermes-setup.exe')
  )
})

test('spawnUpdaterProcess hides the updater console and detaches the child on Windows', () => {
  const calls: Array<{ args: string[]; command: string; options: SpawnOptions }> = []
  let unrefCalls = 0

  const child = {
    pid: 4242,
    unref: () => {
      unrefCalls += 1
    }
  }

  const result = spawnUpdaterProcess(
    'hermes-setup.exe',
    ['--update', '--branch', 'main'],
    { cwd: 'C:\\Hermes', detached: true, stdio: 'ignore' },
    {
      isWindows: true,
      spawnProcess: (command, args, options) => {
        calls.push({ args, command, options })

        return child
      }
    }
  )

  assert.equal(result, child)
  assert.equal(unrefCalls, 1)
  assert.deepEqual(calls, [
    {
      args: ['--update', '--branch', 'main'],
      command: 'hermes-setup.exe',
      options: { cwd: 'C:\\Hermes', detached: true, stdio: 'ignore', windowsHide: true }
    }
  ])
})

test('spawnUpdaterProcess preserves updater options off Windows', () => {
  let capturedOptions: SpawnOptions | undefined

  spawnUpdaterProcess(
    'hermes-setup',
    ['--update'],
    { detached: true, stdio: 'ignore' },
    {
      isWindows: false,
      spawnProcess: (_command, _args, options) => {
        capturedOptions = options

        return { unref: () => {} }
      }
    }
  )

  assert.deepEqual(capturedOptions, { detached: true, stdio: 'ignore' })
})

test('resolveStagedUpdaterBinary hands Windows the staged installer it finds', () => {
  const home = 'C:\\Users\\hermes\\AppData\\Local\\hermes'
  const staged = path.join(home, 'hermes-setup.exe')
  const probed: string[] = []

  const resolved = resolveStagedUpdaterBinary(home, {
    fileExists: candidate => {
      probed.push(candidate)

      return candidate === staged
    },
    isWindows: true
  })

  assert.equal(resolved, staged)
  assert.deepEqual(probed, [staged])
})

test('resolveStagedUpdaterBinary returns null off Windows even when hermes-setup is staged (#74836)', () => {
  const home = '/Users/hermes/.hermes'
  let probes = 0

  const resolved = resolveStagedUpdaterBinary(home, {
    // The installer stages hermes-setup on macOS/Linux too, so "it exists" is
    // the normal case — and precisely the one that must not win.
    fileExists: () => {
      probes += 1

      return true
    },
    isWindows: false
  })

  assert.equal(resolved, null)
  assert.equal(probes, 0)
})

test('resolveStagedUpdaterBinary returns null on Windows when nothing is staged', () => {
  const resolved = resolveStagedUpdaterBinary('C:\\Users\\hermes\\AppData\\Local\\hermes', {
    fileExists: () => false,
    isWindows: true
  })

  assert.equal(resolved, null)
})

test('resolveUpdateScriptHandoff prefers the repo script on Windows when present', () => {
  const root = String.raw`C:\Users\hermes\AppData\Local\hermes\hermes-agent`
  const expected = path.join(root, 'scripts', 'desktop-update', 'windows.ps1')

  const handoff = resolveUpdateScriptHandoff(root, {
    isWindows: true,
    fileExists: candidate => candidate === expected
  })

  assert.ok(handoff)
  assert.equal(handoff.command, 'powershell')
  assert.equal(handoff.scriptPath, expected)
  assert.deepEqual(handoff.args, ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', expected])
})

test('resolveUpdateScriptHandoff falls back to the pre-reorg flat path', () => {
  const root = String.raw`C:\Users\hermes\AppData\Local\hermes\hermes-agent`
  const legacy = path.join(root, 'scripts', 'desktop-update.ps1')

  const handoff = resolveUpdateScriptHandoff(root, {
    isWindows: true,
    fileExists: candidate => candidate === legacy
  })

  assert.ok(handoff)
  assert.equal(handoff.scriptPath, legacy)
})

test('resolveUpdateScriptHandoff returns null when the checkout predates the script', () => {
  const handoff = resolveUpdateScriptHandoff(String.raw`C:\Users\hermes\AppData\Local\hermes\hermes-agent`, {
    isWindows: true,
    fileExists: () => false
  })

  assert.equal(handoff, null)
})

test('resolveUpdateScriptHandoff is Windows-only (POSIX updates in place)', () => {
  const handoff = resolveUpdateScriptHandoff('/home/hermes/.hermes/hermes-agent', {
    isWindows: false,
    fileExists: () => true
  })

  assert.equal(handoff, null)
})

test('wrapHandoffForDetachedConsole runs the script inside a non-detached hidden wrapper console', () => {
  // #116161: `start /min` allocated a NEW (minimized, visible) console for
  // powershell on every hand-off; `detached: true` (DETACHED_PROCESS) would
  // leave the wrapper console-less, forcing the same allocation under `/b`.
  const root = String.raw`C:\Users\hermes\AppData\Local\hermes\hermes-agent`
  const expected = path.join(root, 'scripts', 'desktop-update', 'windows.ps1')

  const handoff = resolveUpdateScriptHandoff(root, {
    isWindows: true,
    fileExists: candidate => candidate === expected
  })

  assert.ok(handoff)
  const value = String.raw`Tom & Jerry %TEMP% ^ | " < > Ł`
  const parameters = { InstallRoot: root, Branch: value, NoGateway: true }
  const wrapped = wrapHandoffForDetachedConsole(expected, parameters, root, { Hermes_Update_Handoff: 'old' })
  const other = wrapHandoffForDetachedConsole(value, { Channel: 'main' }, value, {})

  assert.equal(path.win32.basename(wrapped.command), 'cmd.exe')
  assert.equal(wrapped.detached, false)
  assert.deepEqual(wrapped.args, other.args)
  assert.equal(wrapped.env.Hermes_Update_Handoff, undefined)
  assert.deepEqual(wrapped.args.slice(0, 3), ['/d', '/s', '/c'])
  assert.match(wrapped.args[3]!, /\\powershell\.exe$/i)
  assert.equal(wrapped.args.at(-2), '-EncodedCommand')
  assert.doesNotMatch(wrapped.args.join(' '), /[%&|^<>]/)
  assert.deepEqual(JSON.parse(wrapped.env.HERMES_UPDATE_HANDOFF!), { script: expected, parameters, cwd: root })
})

const windows = process.platform === 'win32'
const hasPowerShell = windows || spawnSync('pwsh', ['-NoProfile', '-Command', 'exit 0']).status === 0

test.runIf(hasPowerShell)(
  'PowerShell receives literal named hand-off values',
  async () => {
    const cwd = await fs.mkdtemp(path.join(os.tmpdir(), 'Tom & Jerry %TEMP% ^ '))
    const script = path.join(cwd, 'handoff.ps1')
    const branch = 'release & %TEMP% ^ | " < > Ł'

    try {
      await fs.writeFile(
        script,
        `
param([string]$Branch, [switch]$NoGateway, [int]$DesktopPid)
if (!$NoGateway -or $DesktopPid -ne 42 -or $env:HERMES_UPDATE_HANDOFF) { exit 3 }
[IO.File]::WriteAllText('result.txt', $Branch)
`
      )
      const wrapped = wrapHandoffForDetachedConsole(
        script,
        { Branch: branch, NoGateway: true, DesktopPid: 42 },
        cwd,
        process.env
      )
      // Off Windows exercise the same encoded launcher without cmd.exe.
      const result = spawnSync(windows ? wrapped.command : 'pwsh', windows ? wrapped.args : wrapped.args.slice(4), {
        cwd: windows ? wrapped.cwd : os.tmpdir(),
        env: wrapped.env,
        windowsHide: true,
        stdio: 'ignore',
        timeout: 10_000
      })
      assert.equal(result.status, 0)
      await vi.waitFor(
        async () => {
          assert.equal(await fs.readFile(path.join(cwd, 'result.txt'), 'utf8'), branch)
        },
        { timeout: 10_000 }
      )
    } finally {
      await fs.rm(cwd, { recursive: true, force: true })
    }
  },
  25_000
)

test('resolvePosixScriptHandoff returns the bash recipe when the script exists', () => {
  const root = '/home/hermes/.hermes/hermes-agent'
  const expected = path.join(root, 'scripts', 'desktop-update', 'posix.sh')

  const handoff = resolvePosixScriptHandoff(root, {
    isWindows: false,
    fileExists: candidate => candidate === expected
  })

  assert.ok(handoff)
  assert.equal(handoff.command, '/bin/bash')
  assert.deepEqual(handoff.args, [expected])
})

test('resolvePosixScriptHandoff is null when the checkout predates the script', () => {
  const handoff = resolvePosixScriptHandoff('/home/hermes/.hermes/hermes-agent', {
    isWindows: false,
    fileExists: () => false
  })

  assert.equal(handoff, null)
})

test('resolvePosixScriptHandoff is null on Windows', () => {
  const handoff = resolvePosixScriptHandoff(String.raw`C:\Users\hermes\AppData\Local\hermes\hermes-agent`, {
    isWindows: true,
    fileExists: () => true
  })

  assert.equal(handoff, null)
})

test('collectRelaunchArgs drops Electron internals, keeps user/launcher args', () => {
  const argv = [
    '--type=renderer',
    '--user-data-dir=/tmp/x',
    '--enable-features=A,B',
    '--field-trial-handle=123',
    '--enable-logging',
    '--log-file=/tmp/log',
    '--lang=en-US',
    '--inspect=9229',
    '--remote-debugging-port=9222',
    '--no-sandbox',
    'hermes://open/session/abc',
    '--profile=work'
  ]

  assert.deepEqual(collectRelaunchArgs(argv), ['--no-sandbox', 'hermes://open/session/abc', '--profile=work'])
  assert.deepEqual(collectRelaunchArgs(undefined), [])
})

test('collectRelaunchArgs: filters --inspect-brk and --inspect-wait variants', () => {
  // --inspect alone was covered by the argv fixture above; these variants
  // were absent from INTERNAL_ARG_PREFIXES and would cause the relaunched
  // app to hang waiting for a debugger that is not there.
  assert.deepEqual(collectRelaunchArgs(['--inspect-brk']), [])
  assert.deepEqual(collectRelaunchArgs(['--inspect-brk=9229']), [])
  assert.deepEqual(collectRelaunchArgs(['--inspect-wait']), [])
  assert.deepEqual(collectRelaunchArgs(['--inspect-wait=9229']), [])
  // User-supplied flags must survive alongside the filtered debug flag.
  assert.deepEqual(collectRelaunchArgs(['--inspect-brk=9229', '--my-flag']), ['--my-flag'])
  // Mid-argv: debug flag embedded between user flags (the actual regression shape).
  assert.deepEqual(collectRelaunchArgs(['--my-flag', '--inspect-brk=9229', '--other-flag']), ['--my-flag', '--other-flag'])
})

test('sandboxFallbackFromEnv: ELECTRON_DISABLE_SANDBOX / --no-sandbox opt out', () => {
  assert.equal(sandboxFallbackFromEnv({ ELECTRON_DISABLE_SANDBOX: '1' }, []), true)
  assert.equal(sandboxFallbackFromEnv({ ELECTRON_DISABLE_SANDBOX: 'true' }, []), true)
  assert.equal(sandboxFallbackFromEnv({}, ['--no-sandbox']), true)
  assert.equal(sandboxFallbackFromEnv({ ELECTRON_DISABLE_SANDBOX: '0' }, []), false)
  assert.equal(sandboxFallbackFromEnv({}, []), false)
})

// ── observeUpdaterHandoff (#66753) ──────────────────────────────────────────

class FakeChild {
  pid = 1234
  listeners = new Map<string, Array<(...args: unknown[]) => void>>()
  removed: string[] = []

  unref() {}

  once(event: string, listener: (...args: unknown[]) => void) {
    const arr = this.listeners.get(event) ?? []

    arr.push(listener)
    this.listeners.set(event, arr)

    return this
  }

  removeListener(event: string, _listener: (...args: unknown[]) => void) {
    this.removed.push(event)

    return this
  }

  emit(event: string, ...args: unknown[]) {
    for (const listener of this.listeners.get(event) ?? []) {
      listener(...args)
    }
  }
}

function manualTimer() {
  const pending: Array<() => void> = []

  return {
    deps: {
      setTimeoutFn: (callback: () => void, _ms: number) => {
        pending.push(callback)

        return 0
      },
      clearTimeoutFn: () => {}
    },
    fire: () => {
      for (const callback of pending.splice(0)) {
        callback()
      }
    }
  }
}

test('observeUpdaterHandoff reports a spawn error instead of settling ok', async () => {
  const child = new FakeChild()
  const timer = manualTimer()
  const outcomePromise = observeUpdaterHandoff(child, 2500, timer.deps)

  const err: Error & { code?: string } = new Error('spawn ENOENT')

  err.code = 'ENOENT'
  child.emit('error', err)

  const outcome = await outcomePromise

  assert.equal(outcome.ok, false)
  assert.equal(outcome.reason, 'spawn-error')
  assert.match(outcome.message ?? '', /ENOENT/)
})

test('observeUpdaterHandoff reports a non-zero early exit', async () => {
  const child = new FakeChild()
  const timer = manualTimer()
  const outcomePromise = observeUpdaterHandoff(child, 2500, timer.deps)

  child.emit('exit', 127, null)

  const outcome = await outcomePromise

  assert.equal(outcome.ok, false)
  assert.equal(outcome.reason, 'early-exit')
  assert.equal(outcome.code, 127)
})

test('describeUpdaterHandoffFailure leads with plain copy and confines the raw outcome to Details', () => {
  for (const raw of ['updater exited 127 before the settle window elapsed', 'updater spawn failed: ENOENT']) {
    const text = describeUpdaterHandoffFailure({ message: raw })
    const [lead, details] = text.split('\n\nDetails: ')

    assert.ok(lead && !lead.includes(raw))
    assert.equal(details, raw)
  }

  assert.doesNotMatch(describeUpdaterHandoffFailure({}), /Details:/)
})

test('observeUpdaterHandoff reports a signal death inside the window', async () => {
  const child = new FakeChild()
  const timer = manualTimer()
  const outcomePromise = observeUpdaterHandoff(child, 2500, timer.deps)

  child.emit('exit', null, 'SIGTERM')

  const outcome = await outcomePromise

  assert.equal(outcome.ok, false)
  assert.equal(outcome.reason, 'early-exit')
  assert.equal(outcome.signal, 'SIGTERM')
})

test('observeUpdaterHandoff accepts a clean exit 0 (Windows cmd start wrapper)', async () => {
  const child = new FakeChild()
  const timer = manualTimer()
  const outcomePromise = observeUpdaterHandoff(child, 2500, timer.deps)

  child.emit('exit', 0, null)

  const outcome = await outcomePromise

  assert.equal(outcome.ok, true)
  assert.equal(outcome.code, 0)
})

test('observeUpdaterHandoff settles ok when the child survives the window', async () => {
  const child = new FakeChild()
  const timer = manualTimer()
  const outcomePromise = observeUpdaterHandoff(child, 2500, timer.deps)

  timer.fire()

  const outcome = await outcomePromise

  assert.equal(outcome.ok, true)
  assert.equal(outcome.reason, undefined)
  // Listeners must be detached so a post-quit late exit can't fire them.
  assert.deepEqual(child.removed.sort(), ['error', 'exit'])
})

test('observeUpdaterHandoff ignores events after the first settle', async () => {
  const child = new FakeChild()
  const timer = manualTimer()
  const outcomePromise = observeUpdaterHandoff(child, 2500, timer.deps)

  child.emit('exit', 1, null)
  child.emit('error', new Error('late'))
  timer.fire()

  const outcome = await outcomePromise

  assert.equal(outcome.ok, false)
  assert.equal(outcome.reason, 'early-exit')
})

test('observeUpdaterHandoff settles ok for children without an event interface', async () => {
  const timer = manualTimer()
  const outcomePromise = observeUpdaterHandoff({ pid: 1, unref: () => {} }, 2500, timer.deps)

  timer.fire()

  const outcome = await outcomePromise

  assert.equal(outcome.ok, true)
})

test.skipIf(process.platform === 'win32')('launcherInstallDirectory returns the root the launcher reports', async () => {
  const dir = await realpathMkdtemp('launcher-install-')
  const reported = await fs.realpath(await fs.mkdir(path.join(dir, 'hermes-agent')).then(() => path.join(dir, 'hermes-agent')))
  const launcher = await writeLauncher(dir, `printf 'Hermes Agent v0.22.1\\nInstall directory: ${reported}\\n'`)

  assert.equal(launcherInstallDirectory(launcher), reported)
})

test.skipIf(process.platform === 'win32')('launcherInstallDirectory stays null when the launcher reports nothing', async () => {
  const dir = await realpathMkdtemp('launcher-install-')

  for (const body of ["printf 'Hermes Agent v0.22.1\\n'", 'exit 3']) {
    const launcher = await writeLauncher(dir, body)

    assert.equal(launcherInstallDirectory(launcher), null)
  }
})

// The backend resolver runs on Electron's main thread, pool resolves included (every tick of
// reensureDuringRestart): the `--version` probe must not block it, and a launcher that never
// names its root must not pay a fresh spawn on each resolve.
test.skipIf(process.platform === 'win32')('launcherInstallRoot probes off the main thread, once for concurrent callers', async () => {
  const dir = await realpathMkdtemp('launcher-root-')
  const reported = await fs.realpath(await fs.mkdir(path.join(dir, 'hermes-agent')).then(() => path.join(dir, 'hermes-agent')))
  const calls = path.join(dir, 'calls')
  const launcher = await writeLauncher(dir, `echo x >> ${calls}; sleep 0.4; printf 'Install directory: ${reported}\\n'`)
  let ticked = false
  const timer = setTimeout(() => { ticked = true }, 50)

  const first = launcherInstallRoot(launcher)
  const second = launcherInstallRoot(launcher)

  assert.ok(first instanceof Promise, 'the probe must not run synchronously on the caller')
  assert.deepEqual(await Promise.all([first, second]), [reported, reported])
  clearTimeout(timer)
  assert.equal(ticked, true, 'the event loop kept running while the launcher probed')
  assert.equal((await fs.readFile(calls, 'utf8')).trim().split('\n').length, 1)
})

// A miss is cached briefly, not forever: the ticket resolver retries after a failure, and a
// permanent miss would keep the override rootless until Desktop restarts.
test.skipIf(process.platform === 'win32')('launcherInstallRoot caches a miss for a short window, then retries and keeps the root', async () => {
  const dir = await realpathMkdtemp('launcher-root-')
  const reported = await fs.realpath(await fs.mkdir(path.join(dir, 'hermes-agent')).then(() => path.join(dir, 'hermes-agent')))
  const calls = path.join(dir, 'calls')
  const launcher = await writeLauncher(dir, `echo x >> ${calls}; printf 'Hermes Agent v0.22.1\\n'`)
  const count = async () => (await fs.readFile(calls, 'utf8')).trim().split('\n').length
  const now = vi.spyOn(Date, 'now')

  try {
    now.mockReturnValue(1_000_000)
    assert.equal(await launcherInstallRoot(launcher), undefined)
    assert.equal(await launcherInstallRoot(launcher), undefined)
    assert.equal(await count(), 1, 'a miss inside the window does not spawn again')

    await writeLauncher(dir, `echo x >> ${calls}; printf 'Install directory: ${reported}\\n'`)
    now.mockReturnValue(1_000_000 + LAUNCHER_ROOT_MISS_TTL_MS + 1)
    assert.equal(await launcherInstallRoot(launcher), reported)
    await writeLauncher(dir, 'exit 3')
    assert.equal(await launcherInstallRoot(launcher), reported)
    assert.equal(await count(), 2)
  } finally { now.mockRestore() }
})

async function realpathMkdtemp(prefix: string): Promise<string> {
  return fs.realpath(await fs.mkdtemp(path.join(os.tmpdir(), prefix)))
}

/** A POSIX script stands in for the installation launcher's --version boundary. */
async function writeLauncher(dir: string, body: string): Promise<string> {
  const file = path.join(dir, 'hermes')
  await fs.writeFile(file, `#!/bin/sh\n${body}\n`, { mode: 0o755 })

  return file
}

test.skipIf(process.platform === 'win32')(
  'the ticket-minting launcher probe honours HERMES_PROBE_TIMEOUT_MS',
  async (): Promise<void> => {
    // The ticket path and the usability path must share one budget knob: a
    // stalled machine must not time out ticket minting (which forgets the
    // canonical endpoint) while the runtime probe itself still succeeds.
    const dir: string = await realpathMkdtemp('launcher-budget-')
    const launcher: string = await writeLauncher(dir, 'sleep 30')
    vi.stubEnv('HERMES_PROBE_TIMEOUT_MS', '300')

    try {
      const started: number = Date.now()
      assert.equal(launcherInstallDirectory(launcher), null)
      assert.ok(
        Date.now() - started < 5_000,
        'the ticket probe must honour the configured budget instead of a hardcoded one'
      )
    } finally {
      vi.unstubAllEnvs()
    }
  }
)
