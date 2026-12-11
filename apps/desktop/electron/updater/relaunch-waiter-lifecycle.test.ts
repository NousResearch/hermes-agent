import assert from 'node:assert/strict'
import { type ChildProcess, spawn, spawnSync } from 'node:child_process'
import { once } from 'node:events'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { test, vi } from 'vitest'

import {
  buildRelaunchWaiterArgs,
  POWERSHELL_PATH,
  RELAUNCH_WAITER_LOG_TAIL_BYTES,
  type RelaunchWaiterHandle,
  type SpawnWaiter,
  startRelaunchWaiter,
  waiterLogTail
} from './relaunch-waiter'

const scriptPath: string = path.resolve(import.meta.dirname, '../../scripts/update-relaunch-waiter.ps1')

async function stop(child: ChildProcess | undefined): Promise<void> {
  if (child?.pid && child.exitCode === null && child.signalCode === null) {
    const exited = once(child, 'close')
    child.kill()
    await exited
  }
}

for (const mode of [
  { name: 'ready', ready: true },
  { name: 'silent', ready: false },
  { name: 'spawn-error', ready: false, missing: true },
  { name: 'early-exit', ready: false, earlyExit: true },
  { name: 'cancel-timeout', ready: true, refuseKill: true },
  { name: 'startup-cancel-timeout', ready: false, refuseKill: true },
  { name: 'cleanup-error', ready: true, refuseCleanup: true }
]) {
  test(`waiter ownership survives its complete lifecycle (${mode.name})`, async (): Promise<void> => {
    let child: ChildProcess | undefined
    let originalKill: ChildProcess['kill'] | undefined
    let stage: string = ''
    let closed: boolean = false
    const cleanupError: Error = new Error('fixture staging cleanup refused')

    const start: SpawnWaiter = (command: string, args: string[], options: Parameters<SpawnWaiter>[2]): ChildProcess => {
      stage = path.dirname(args[args.indexOf('-ReadyFile') + 1])
      const readyFile: string = path.join(stage, 'ready.txt')
      assert.equal(
        command,
        path.win32.join(process.env.SystemRoot || process.env.SYSTEMROOT || 'C:\\Windows', 'System32', 'cmd.exe')
      )
      assert.deepEqual(options, { cwd: os.tmpdir(), detached: false, stdio: 'ignore', windowsHide: true })
      assert.notEqual(stage, path.dirname(scriptPath))
      assert.deepEqual(fs.readFileSync(path.join(stage, 'update-relaunch-waiter.ps1')), fs.readFileSync(scriptPath))
      assert.deepEqual(args, [
        '/d',
        '/s',
        '/c',
        POWERSHELL_PATH,
        '-NoProfile',
        '-NonInteractive',
        '-ExecutionPolicy',
        'Bypass',
        '-File',
        path.join(stage, 'update-relaunch-waiter.ps1'),
        '-ProcessId',
        String(process.pid),
        '-ProcessStartTimeMs',
        '1000000',
        '-IdentityName',
        'disposable-waiter-test',
        '-ReadyFile',
        readyFile,
        '-TimeoutSeconds',
        '900'
      ])
      child = spawn(
        mode.missing ? path.join(stage, 'missing.exe') : process.execPath,
        [
          '-e',
          `
        const fs = require('node:fs');
        if (process.env.TEST_EXIT === 'yes') process.exit(3);
        if (process.env.TEST_READY === 'yes') fs.writeFileSync(process.env.READY_FILE, 'ready');
        setInterval(() => {}, 1000);
      `
        ],
        {
          ...options,
          env: {
            ...process.env,
            READY_FILE: readyFile,
            TEST_READY: mode.ready ? 'yes' : 'no',
            TEST_EXIT: mode.earlyExit ? 'yes' : 'no'
          }
        }
      )
      originalKill = child.kill.bind(child)

      if (mode.refuseKill) {
        child.kill = () => false
      }

      child.once('close', () => {
        closed = true
      })

      return child
    }

    try {
      const starting: Promise<RelaunchWaiterHandle | undefined> = startRelaunchWaiter(
        {
          processId: process.pid,
          processStartTimeMs: 1_000_000,
          identityName: 'disposable-waiter-test',
          scriptPath
        },
        {
          spawn: start,
          kill: child => {
            child.kill()
          },
          handshakeTimeoutMs: mode.ready ? 10_000 : 2_000,
          cancelTimeoutMs: 2_000,
          pollMs: 20
        }
      )

      if (!mode.ready && mode.refuseKill) {
        await assert.rejects(starting, /did not exit after cancellation/)
        assert.equal(closed, false)
        assert.equal(fs.existsSync(stage), true)

        return
      }

      const handle = await starting

      if (mode.ready) {
        assert.ok(handle && typeof handle === 'object', 'readiness must retain the cancellation handle')
        assert.equal(closed, false)

        if (mode.refuseCleanup) {
          const remove = fs.promises.rm.bind(fs.promises)
          vi.spyOn(fs.promises, 'rm').mockImplementation((file, options) => {
            return file === stage ? Promise.reject(cleanupError) : remove(file, options)
          })
        }

        const cancelled = handle.cancel()
        assert.equal(handle.cancel(), cancelled, 'concurrent cancellation shares its result')

        if (mode.refuseKill || mode.refuseCleanup) {
          await assert.rejects(cancelled, error =>
            mode.refuseCleanup
              ? error === cleanupError
              : error instanceof Error && error.message.includes('did not exit after cancellation')
          )
          assert.equal(handle.cancel(), cancelled)
          assert.equal(closed, !mode.refuseKill)
          assert.equal(fs.existsSync(stage), true)

          return
        }

        await cancelled
        await handle.cancel()
      } else {
        assert.equal(handle, undefined, 'a failed start has no live mechanism')
      }

      assert.equal(closed, true, 'the actual child has exited before the caller proceeds')
      assert.equal(fs.existsSync(stage), false)
    } finally {
      vi.restoreAllMocks()

      if (child && originalKill) {
        child.kill = originalKill
      }

      await stop(child)

      if (stage) {
        fs.rmSync(stage, { recursive: true, force: true })
      }
    }
  }, 20_000)
}

test('missing scripts refuse startup before spawning a waiter', async (): Promise<void> => {
  let spawned: boolean = false
  assert.equal(
    await startRelaunchWaiter(
      {
        processId: process.pid,
        processStartTimeMs: 1_000_000,
        identityName: 'disposable-waiter-test',
        scriptPath: path.join(scriptPath, 'absent.ps1')
      },
      {
        spawn: (): never => {
          spawned = true
          throw new Error('missing scripts must not spawn')
        }
      }
    ),
    undefined
  )
  assert.equal(spawned, false)
})

test('stages the waiter without fs.copyFile, which fails on EFS-encrypted resources', async (): Promise<void> => {
  const copyFile = vi
    .spyOn(fs.promises, 'copyFile')
    .mockRejectedValue(Object.assign(new Error('UNKNOWN: unknown error, copyfile'), { code: 'UNKNOWN', errno: -4094 }))

  try {
    let staged: string = ''
    const handle = await startRelaunchWaiter(
      { processId: process.pid, processStartTimeMs: 1_000_000, identityName: 'disposable-waiter-test', scriptPath },
      {
        pollMs: 20,
        spawn: (_command, args, options): ChildProcess => {
          assert.ok(args.includes('-File'))
          staged = args[args.indexOf('-File') + 1]
          assert.deepEqual(fs.readFileSync(staged), fs.readFileSync(scriptPath))

          return spawn(process.execPath, ['-e', 'process.exit(2)'], { ...options, stdio: 'ignore' })
        }
      }
    )

    assert.equal(handle, undefined, 'the fixture child exits before its handshake')
    assert.equal(fs.existsSync(path.dirname(staged)), false, 'a failed start cleans its staging dir')
    assert.equal(copyFile.mock.calls.length, 0)
  } finally {
    copyFile.mockRestore()
  }
})

test('every failed start tells the log why it failed', async (): Promise<void> => {
  const logs: string[] = []
  const log = (message: string): void => void logs.push(message)

  await startRelaunchWaiter(
    {
      processId: process.pid,
      processStartTimeMs: 1_000_000,
      identityName: 'disposable-waiter-test',
      scriptPath: path.join(scriptPath, 'absent.ps1')
    },
    { log }
  )
  assert.match(logs.join('\n'), /cannot copy .*absent\.ps1/)

  logs.length = 0
  await startRelaunchWaiter(
    { processId: process.pid, processStartTimeMs: 1_000_000, identityName: 'disposable-waiter-test', scriptPath },
    {
      log,
      spawn: (): never => {
        throw new Error('EACCES fixture')
      }
    }
  )
  assert.match(logs.join('\n'), /spawning .*powershell\.exe threw: Error: EACCES fixture/)

  logs.length = 0
  await startRelaunchWaiter(
    { processId: process.pid, processStartTimeMs: 1_000_000, identityName: 'disposable-waiter-test', scriptPath },
    {
      log,
      pollMs: 20,
      spawn: (_command, _args, options): ChildProcess =>
        spawn(process.execPath, ['-e', 'process.exit(2)'], { ...options, stdio: 'ignore' })
    }
  )
  assert.match(logs.join('\n'), /exited before its handshake after \d+ms \(exit code 2/)

  logs.length = 0
  await startRelaunchWaiter(
    { processId: process.pid, processStartTimeMs: 1_000_000, identityName: 'disposable-waiter-test', scriptPath },
    {
      log,
      pollMs: 20,
      handshakeTimeoutMs: 200,
      kill: child => {
        child.kill()
      },
      spawn: (_command, _args, options): ChildProcess =>
        spawn(process.execPath, ['-e', 'setInterval(() => {}, 1000)'], { ...options, stdio: 'ignore' })
    }
  )
  assert.match(logs.join('\n'), /no handshake within 200ms \(pid \d+\); stopping it/)
}, 20_000)

test('the script log report keeps only this attempt, reads a bounded suffix, and decodes UTF-8', (): void => {
  const dir: string = fs.mkdtempSync(path.join(os.tmpdir(), 'waiter-log-'))
  const file: string = path.join(dir, 'waiter.log')

  try {
    // Older attempt's lines, then enough filler to push them past the bounded read.
    const filler: string = `t [hermes-relaunch-old] pid=1 ${'x'.repeat(200)}\n`.repeat(
      Math.ceil(RELAUNCH_WAITER_LOG_TAIL_BYTES / 200) + 5
    )

    fs.writeFileSync(
      file,
      `t [hermes-relaunch-gone] pid=2 stale line\n${filler}t [hermes-relaunch-me] pid=3 pfad C:\\Benutzer\\Jörg fehlgeschlagen\nt [hermes-relaunch-other] pid=4 not mine\n`,
      'utf8'
    )

    const report: string = waiterLogTail(file, 'hermes-relaunch-me')
    assert.match(report, /Jörg fehlgeschlagen/)
    assert.doesNotMatch(report, /not mine|stale line|\[hermes-relaunch-old\]/)
    assert.equal(waiterLogTail(file, 'hermes-relaunch-gone'), `${file}:\nno lines from this attempt`)
    // Every physical line of a multi-line script error carries the tag, so none is dropped.
    fs.writeFileSync(
      file,
      [
        't [hermes-relaunch-me] pid=3 failed: Exception: run.ps1:1',
        't [hermes-relaunch-me] pid=3 Line |',
        't [hermes-relaunch-me] pid=3  | first line second line third line',
        't [hermes-relaunch-other] pid=4 not mine'
      ].join('\n'),
      'utf8'
    )
    const multi: string = waiterLogTail(file, 'hermes-relaunch-me')
    assert.match(multi, /Line \|/)
    assert.match(multi, /third line/)
    assert.doesNotMatch(multi, /not mine/)
    assert.match(waiterLogTail(path.join(dir, 'absent.log'), 'x'), /not written/)
  } finally {
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

test('buildRelaunchWaiterArgs appends staged registration parameters only when provided', (): void => {
  const base = {
    processId: 42,
    processStartTimeMs: 1_000_000,
    identityName: 'NousResearch.HermesBundled',
    scriptPath: 'C:\\temp\\update-relaunch-waiter.ps1'
  }

  const plain = buildRelaunchWaiterArgs(base, 'C:\\temp\\ready.txt')
  assert.equal(plain.includes('-StagedPackageFullName'), false)
  assert.equal(plain.includes('-FallbackInstallerFile'), false)

  const staged = buildRelaunchWaiterArgs(
    {
      ...base,
      stagedPackageFullName: 'NousResearch.HermesBundled_26.1201.2.4413_x64__e60prshbsznhj',
      fallbackInstallerFile: 'C:\\Users\\hermes\\update.appinstaller'
    },
    'C:\\temp\\ready.txt'
  )

  assert.deepEqual(staged.slice(-4), [
    '-StagedPackageFullName',
    'NousResearch.HermesBundled_26.1201.2.4413_x64__e60prshbsznhj',
    '-FallbackInstallerFile',
    'C:\\Users\\hermes\\update.appinstaller'
  ])
})

const powershell = ['pwsh', 'powershell'].find(
  shell => spawnSync(shell, ['-NoProfile', '-Command', 'exit 0']).status === 0
)

test.skipIf(!powershell)(
  'a staged registration that throws after Hermes quit still opens the fallback descriptor',
  (): void => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'relaunch-staged-throw-'))
    const quote = (value: string): string => `'${value.replaceAll("'", "''")}'`
    const fallback = path.join(root, 'update.appinstaller')
    const calls = path.join(root, 'calls.txt')
    const wrapper = path.join(root, 'run.ps1')
    fs.writeFileSync(fallback, '<AppInstaller />')

    // The parent has exited, the WinRT projection throws, and the descriptor install publishes 2.0.0.0.
    // The BOM and UTF8 log keep non-ASCII temp paths intact under Windows PowerShell 5.1.
    fs.writeFileSync(
      wrapper,
      `\uFEFF
$global:opened = $false
function Start-Sleep { param($Milliseconds, $Seconds) }
function Get-Process { param($Id, $ErrorAction) return $null }
function Get-AppxPackage {
  param($Name)
  $version = if ($global:opened) { '2.0.0.0' } else { '1.0.0.0' }
  return [pscustomobject]@{ Version = $version; PackageFamilyName = 'audit-only_e60prshbsznhj'; PackageFullName = "audit-only_$($version)_x64__e60prshbsznhj" }
}
function Get-AppxPackageManifest {
  return [pscustomobject]@{ Package = [pscustomobject]@{ Applications = [pscustomobject]@{ Application = [pscustomobject]@{ Id = 'Hermes' } } } }
}
function Add-Type { throw 'WinRT projection unavailable' }
function Start-Process {
  param($FilePath)
  Add-Content -LiteralPath ${quote(calls)} -Value $FilePath -Encoding UTF8
  if ($FilePath -like '*.appinstaller') { $global:opened = $true }
}
& ${quote(scriptPath)} -ProcessId $PID -ProcessStartTimeMs 1 -IdentityName audit-only -ReadyFile ${quote(path.join(root, 'ready.txt'))} -TimeoutSeconds 10 -PollMillis 1 -StagedPackageFullName 'audit-only_2.0.0.0_x64__e60prshbsznhj' -FallbackInstallerFile ${quote(fallback)}
exit $LASTEXITCODE
`,
      'utf8'
    )

    try {
      const result = spawnSync(powershell!, ['-NoProfile', '-NonInteractive', '-File', wrapper], {
        encoding: 'utf8',
        env: { ...process.env, TEMP: root, TMP: root },
        timeout: 30_000
      })

      assert.equal(result.status, 0, result.stdout + result.stderr)
      assert.deepEqual(fs.readFileSync(calls, 'utf8').trim().split(/\r?\n/), [
        fallback,
        'shell:AppsFolder\\audit-only_e60prshbsznhj!Hermes'
      ])
    } finally {
      fs.rmSync(root, { recursive: true, force: true })
    }
  },
  40_000
)

test.skipIf(!powershell)(
  'processes still running from the old package are stopped, with their children, before the swap',
  (): void => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'relaunch-package-release-'))
    const quote = (value: string): string => `'${value.replaceAll("'", "''")}'`
    const fallback = path.join(root, 'update.appinstaller')
    const calls = path.join(root, 'calls.txt')
    const wrapper = path.join(root, 'run.ps1')
    fs.writeFileSync(fallback, '<AppInstaller />')

    // Hermes has quit; the gateway it started (4242) still runs from the package's payload with a
    // shell child (4343). 77 runs from elsewhere, and 88 only reuses a dead parent's PID: an older
    // process whose ParentProcessId names 4242. Windows refuses the swap while 4242 or 4343 runs.
    fs.writeFileSync(
      wrapper,
      `\uFEFF
$global:opened = $false
$install = 'C:\\Program Files\\WindowsApps\\audit-only_1.0.0.0_x64__e60prshbsznhj'
$born = [datetime]'2026-12-11T13:06:00'
function Start-Sleep { param($Milliseconds, $Seconds) }
function Get-Process { param($Id, $ErrorAction) return $null }
function Get-AppxPackage {
  param($Name)
  $version = if ($global:opened) { '2.0.0.0' } else { '1.0.0.0' }
  return [pscustomobject]@{ Version = $version; PackageFamilyName = 'audit-only_e60prshbsznhj'; PackageFullName = "audit-only_$($version)_x64__e60prshbsznhj"; InstallLocation = $install }
}
function Get-AppxPackageManifest {
  return [pscustomobject]@{ Package = [pscustomobject]@{ Applications = [pscustomobject]@{ Application = [pscustomobject]@{ Id = 'Hermes' } } } }
}
function Get-CimInstance {
  param($ClassName)
  @(
    [pscustomobject]@{ ProcessId = 4242; ParentProcessId = 10504; Name = 'python.exe'; ExecutablePath = "$install\\app\\resources\\agent-payload\\python.exe"; CreationDate = $born },
    [pscustomobject]@{ ProcessId = 4343; ParentProcessId = 4242; Name = 'cmd.exe'; ExecutablePath = 'C:\\Windows\\System32\\cmd.exe'; CreationDate = $born.AddMinutes(1) },
    [pscustomobject]@{ ProcessId = 88; ParentProcessId = 4242; Name = 'svchost.exe'; ExecutablePath = 'C:\\Windows\\System32\\svchost.exe'; CreationDate = $born.AddDays(-1) },
    [pscustomobject]@{ ProcessId = 77; ParentProcessId = 1; Name = 'explorer.exe'; ExecutablePath = 'C:\\Windows\\explorer.exe'; CreationDate = $born }
  )
}
function Stop-Process {
  param($Id, [switch]$Force, $ErrorAction)
  Add-Content -LiteralPath ${quote(calls)} -Value "stop:$Id" -Encoding UTF8
}
function Add-Type {
  Add-Content -LiteralPath ${quote(calls)} -Value 'register' -Encoding UTF8
  throw 'WinRT projection unavailable'
}
function Start-Process {
  param($FilePath)
  Add-Content -LiteralPath ${quote(calls)} -Value $FilePath -Encoding UTF8
  if ($FilePath -like '*.appinstaller') { $global:opened = $true }
}
& ${quote(scriptPath)} -ProcessId $PID -ProcessStartTimeMs 1 -IdentityName audit-only -ReadyFile ${quote(path.join(root, 'ready.txt'))} -TimeoutSeconds 10 -PollMillis 1 -PackageExitGraceSeconds 0 -StagedPackageFullName 'audit-only_2.0.0.0_x64__e60prshbsznhj' -FallbackInstallerFile ${quote(fallback)}
exit $LASTEXITCODE
`,
      'utf8'
    )

    try {
      const result = spawnSync(powershell!, ['-NoProfile', '-NonInteractive', '-File', wrapper], {
        encoding: 'utf8',
        env: { ...process.env, TEMP: root, TMP: root },
        timeout: 30_000
      })

      assert.equal(result.status, 0, result.stdout + result.stderr)
      const lines = fs.readFileSync(calls, 'utf8').trim().split(/\r?\n/)
      const register = lines.indexOf('register')
      assert.deepEqual(lines.slice(0, register).sort(), ['stop:4242', 'stop:4343'])
      assert.deepEqual(lines.slice(register), [
        'register',
        fallback,
        'shell:AppsFolder\\audit-only_e60prshbsznhj!Hermes'
      ])
    } finally {
      fs.rmSync(root, { recursive: true, force: true })
    }
  },
  40_000
)
