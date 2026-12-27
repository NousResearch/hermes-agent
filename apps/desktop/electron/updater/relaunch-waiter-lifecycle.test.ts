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
      const payload = JSON.parse(options.env.HERMES_UPDATE_HANDOFF!)
      stage = path.dirname(payload.parameters.ReadyFile)
      const readyFile: string = path.join(stage, 'ready.txt')
      assert.equal(
        command,
        path.win32.join(process.env.SystemRoot || process.env.SYSTEMROOT || 'C:\\Windows', 'System32', 'cmd.exe')
      )
      assert.equal(options.cwd, path.win32.dirname(command))
      assert.equal(options.detached, false)
      assert.equal(options.windowsHide, true)
      assert.equal(options.stdio, 'ignore')
      assert.notEqual(stage, path.dirname(scriptPath))
      assert.deepEqual(fs.readFileSync(path.join(stage, 'update-relaunch-waiter.ps1')), fs.readFileSync(scriptPath))
      assert.deepEqual(args.slice(0, 3), ['/d', '/s', '/c'])
      assert.equal(path.win32.resolve(options.cwd, args[3]), POWERSHELL_PATH)
      assert.equal(args.at(-2), '-EncodedCommand')
      assert.ok(!args.join(' ').includes(stage))
      assert.deepEqual(payload, {
        cwd: os.tmpdir(),
        script: path.join(stage, 'update-relaunch-waiter.ps1'),
        parameters: {
          ProcessId: process.pid,
          ProcessStartTimeMs: 1000000,
          IdentityName: 'disposable-waiter-test',
          ReadyFile: readyFile,
          TimeoutSeconds: 900
        }
      })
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
          cwd: os.tmpdir(),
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
        spawn: (_command, _args, options): ChildProcess => {
          staged = JSON.parse(options.env.HERMES_UPDATE_HANDOFF!).script
          assert.deepEqual(fs.readFileSync(staged), fs.readFileSync(scriptPath))

          return spawn(process.execPath, ['-e', 'process.exit(2)'], { ...options, cwd: os.tmpdir(), stdio: 'ignore' })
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
        spawn(process.execPath, ['-e', 'process.exit(2)'], { ...options, cwd: os.tmpdir(), stdio: 'ignore' })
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
        spawn(process.execPath, ['-e', 'setInterval(() => {}, 1000)'], {
          ...options,
          cwd: os.tmpdir(),
          stdio: 'ignore'
        })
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
  assert.equal('StagedPackageFullName' in plain, false)
  assert.equal('FallbackInstallerFile' in plain, false)

  const staged = buildRelaunchWaiterArgs(
    {
      ...base,
      stagedPackageFullName: 'NousResearch.HermesBundled_26.1201.2.4413_x64__e60prshbsznhj',
      fallbackInstallerFile: 'C:\\Users\\hermes\\update.appinstaller'
    },
    'C:\\temp\\ready.txt'
  )

  assert.deepEqual(staged, {
    ...plain,
    StagedPackageFullName: 'NousResearch.HermesBundled_26.1201.2.4413_x64__e60prshbsznhj',
    FallbackInstallerFile: 'C:\\Users\\hermes\\update.appinstaller'
  })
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

// Hermes has quit; the gateway it started (4242) runs from the package's payload and the app paused
// it (pause-for-update: restart when idle). It has a shell child (4343); 77 runs from elsewhere, and
// 88 only reuses a dead parent's PID (born before 4242). Windows refuses the swap while 4242 or 4343 runs.
// `recordOwner` is who wrote the pause record (default: this waiter's app); `reusedPid` is a captured
// PID that another process holds by the time the waiter stops it.
interface PackageReleaseOptions {
  gatewayPolls: number
  drainSeconds: number
  recordOwner?: number
  reusedPid?: number
  /** No App Installer descriptor to fall back to (default: one is downloaded). */
  noFallback?: boolean
  /** The fallback window opens but the version never changes. */
  neverInstalls?: boolean
  /** The parent check throws while Hermes still runs. */
  failBeforeQuit?: boolean
  /** The package query throws once the fallback window is open (after Hermes quit). */
  failAfterQuit?: boolean
  pollMillis?: number
  expectStatus?: number
  /** HRESULTs the WinRT registration call returns, one per attempt; it is faked only when set. */
  registerResults?: number[]
}

function packageReleaseWrapper(root: string, opts: PackageReleaseOptions): string {
  const quote = (value: string): string => `'${value.replaceAll("'", "''")}'`
  const calls = path.join(root, 'calls.txt')
  const record = path.join(root, 'gateway-pause.json')
  const fallback = path.join(root, 'update.appinstaller')

  if (!opts.noFallback) {
    fs.writeFileSync(fallback, '<AppInstaller />')
  }

  return `\uFEFF
$global:opened = $false
$global:polls = 0
$install = 'C:\\Program Files\\WindowsApps\\audit-only_1.0.0.0_x64__e60prshbsznhj'
$born = [datetime]'2026-12-11T13:06:00'
# A fake clock: sleeping advances it, so deadlines pass without real waiting.
$global:clockMs = 0
function Get-Date {
  param([string]$Format)
  $now = (Microsoft.PowerShell.Utility\\Get-Date).AddMilliseconds($global:clockMs)
  if ($Format) { return $now.ToString($Format) }
  return $now
}
function Start-Sleep { param($Milliseconds, $Seconds) $global:clockMs += [double]$Milliseconds + 1000 * [double]$Seconds }
function Get-Process {
  param($Id, $ErrorAction)
  if ($Id -ne $PID) {
    # The live process behind a PID captured in a snapshot; a reused PID names a younger one.
    $start = if ($Id -eq ${opts.reusedPid ?? -1}) { $born.AddHours(1) } elseif ($Id -eq 4343) { $born.AddMinutes(1) } else { $born }
    return [pscustomobject]@{ Id = $Id; StartTime = $start }
  }
  if (${opts.failBeforeQuit ? '$true' : '$false'}) { throw 'process query failed while Hermes still runs' }
  # The quitting app records the gateway it paused while the waiter waits for it to exit.
  Set-Content -LiteralPath ${quote(record)} -Value ('{"owner_pid": ' + ${opts.recordOwner ?? '$PID'} + ', "gateways": [{"pid": 4242, "paused": true}]}')
  return $null
}
function Get-AppxPackage {
  param($Name)
  if ($global:opened -and ${opts.failAfterQuit ? '$true' : '$false'}) { throw 'package query failed after Hermes quit' }
  $version = if ($global:opened -and ${opts.neverInstalls ? '$false' : '$true'}) { '2.0.0.0' } else { '1.0.0.0' }
  return [pscustomobject]@{ Version = $version; PackageFamilyName = 'audit-only_e60prshbsznhj'; PackageFullName = "audit-only_$($version)_x64__e60prshbsznhj"; InstallLocation = $install }
}
function Get-AppxPackageManifest {
  return [pscustomobject]@{ Package = [pscustomobject]@{ Applications = [pscustomobject]@{ Application = [pscustomobject]@{ Id = 'Hermes' } } } }
}
function Get-CimInstance {
  param($ClassName)
  $global:polls++
  $others = @(
    [pscustomobject]@{ ProcessId = 88; ParentProcessId = 4242; Name = 'svchost.exe'; ExecutablePath = 'C:\\Windows\\System32\\svchost.exe'; CreationDate = $born.AddDays(-1) },
    [pscustomobject]@{ ProcessId = 77; ParentProcessId = 1; Name = 'explorer.exe'; ExecutablePath = 'C:\\Windows\\explorer.exe'; CreationDate = $born }
  )
  if ($global:polls -gt ${opts.gatewayPolls}) { return $others }
  Add-Content -LiteralPath ${quote(calls)} -Value 'gateway-alive' -Encoding UTF8
  @(
    [pscustomobject]@{ ProcessId = 4242; ParentProcessId = 10504; Name = 'python.exe'; ExecutablePath = "$install\\app\\resources\\agent-payload\\python.exe"; CreationDate = $born },
    [pscustomobject]@{ ProcessId = 4343; ParentProcessId = 4242; Name = 'cmd.exe'; ExecutablePath = 'C:\\Windows\\System32\\cmd.exe'; CreationDate = $born.AddMinutes(1) }
  ) + $others
}
function Stop-Process {
  param($Id, $InputObject, [switch]$Force, $ErrorAction)
  Add-Content -LiteralPath ${quote(calls)} -Value "stop:$($InputObject.Id)" -Encoding UTF8
}
function Add-Type {
  Add-Content -LiteralPath ${quote(calls)} -Value 'register' -Encoding UTF8
  throw 'WinRT projection unavailable'
}
${
  opts.registerResults
    ? `# PowerShell resolves an alias before a function, so these replace only the WinRT pieces.
$global:registerResults = @(${opts.registerResults.join(', ')})
$global:registerAttempt = 0
function Fake-NewPackageRegistrar { return 'registrar' }
function Fake-InvokePackageRegistration {
  param($Registrar, $FullName, $Options)
  Add-Content -LiteralPath ${quote(calls)} -Value "register:$Options" -Encoding UTF8
  $hr = $global:registerResults[$global:registerAttempt]
  $global:registerAttempt++
  if ($hr -eq 0) { $global:opened = $true; return [pscustomobject]@{ ExtendedErrorCode = $null; ErrorText = '' } }
  return [pscustomobject]@{ ExtendedErrorCode = [pscustomobject]@{ HResult = $hr }; ErrorText = 'Running apps: python.exe' }
}
Set-Alias New-PackageRegistrar Fake-NewPackageRegistrar
Set-Alias Invoke-PackageRegistration Fake-InvokePackageRegistration`
    : ''
}
function Start-Process {
  param($FilePath)
  Add-Content -LiteralPath ${quote(calls)} -Value $FilePath -Encoding UTF8
  if ($FilePath -like '*.appinstaller') { $global:opened = $true }
  if ($FilePath -like 'shell:*') { Set-Content -LiteralPath ${quote(path.join(root, 'launched-at-ms.txt'))} -Value $global:clockMs }
}
& ${quote(scriptPath)} -ProcessId $PID -ProcessStartTimeMs 1 -IdentityName audit-only -ReadyFile ${quote(path.join(root, 'ready.txt'))} -TimeoutSeconds 300 -PollMillis ${opts.pollMillis ?? 1} -PackageExitGraceSeconds 0 -GatewayDrainSeconds ${opts.drainSeconds} -GatewayPauseRecord ${quote(record)} -StagedPackageFullName 'audit-only_2.0.0.0_x64__e60prshbsznhj' -FallbackInstallerFile ${quote(fallback)}
exit $LASTEXITCODE
`
}

function runPackageRelease(opts: PackageReleaseOptions): {
  lines: string[]
  log: string
  recordLeft: boolean
  launchedAtMs?: number
} {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'relaunch-package-release-'))
  const wrapper = path.join(root, 'run.ps1')
  fs.writeFileSync(wrapper, packageReleaseWrapper(root, opts), 'utf8')

  try {
    const result = spawnSync(powershell!, ['-NoProfile', '-NonInteractive', '-File', wrapper], {
      encoding: 'utf8',
      env: { ...process.env, TEMP: root, TMP: root },
      timeout: 30_000
    })

    const log = path.join(root, 'hermes-relaunch-waiter.log')
    const logText = fs.existsSync(log) ? fs.readFileSync(log, 'utf8') : ''
    const calls = path.join(root, 'calls.txt')
    const launched = path.join(root, 'launched-at-ms.txt')
    assert.equal(result.status, opts.expectStatus ?? 0, `${result.stdout}${result.stderr}\n${logText}`)

    return {
      lines: fs.existsSync(calls) ? fs.readFileSync(calls, 'utf8').trim().split(/\r?\n/) : [],
      launchedAtMs: fs.existsSync(launched) ? Number(fs.readFileSync(launched, 'utf8').trim()) : undefined,
      log: logText,
      recordLeft: fs.existsSync(path.join(root, 'gateway-pause.json'))
    }
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
}

test.skipIf(!powershell)(
  'a gateway the app paused drains and exits on its own before the swap: nothing is stopped',
  (): void => {
    const { lines, log } = runPackageRelease({ gatewayPolls: 3, drainSeconds: 120 })

    // The swap waits for the gateway to leave (3 polls see it alive), and nothing is stopped.
    assert.deepEqual(lines.slice(0, 4), ['gateway-alive', 'gateway-alive', 'gateway-alive', 'register'])
    assert.match(lines[4] ?? '', /update\.appinstaller$/)
    assert.deepEqual(lines.slice(5), ['shell:AppsFolder\\audit-only_e60prshbsznhj!Hermes'])
    assert.match(log, /waiting up to \d+s for paused gateway pid=4242 to finish its work and exit/)
  },
  40_000
)

test.skipIf(!powershell)(
  'what still runs from the old package after its drain window is stopped, with its children, before the swap',
  (): void => {
    const { lines, log } = runPackageRelease({ gatewayPolls: 1_000_000, drainSeconds: 0 })
    const register = lines.indexOf('register')

    assert.deepEqual(
      lines
        .slice(0, register)
        .filter(line => line.startsWith('stop:'))
        .sort(),
      ['stop:4242', 'stop:4343']
    )
    assert.equal(lines.slice(register).filter(line => line.startsWith('stop:')).length, 0)
    assert.match(log, /stopping pid=4242 python\.exe: the paused gateway did not exit within its drain window/)
  },
  40_000
)

test.skipIf(!powershell)(
  "another app's pause record is left in place and buys its gateway no drain window here",
  (): void => {
    const { lines, log, recordLeft } = runPackageRelease({
      gatewayPolls: 1_000_000,
      drainSeconds: 120,
      recordOwner: 999
    })
    const register = lines.indexOf('register')

    assert.match(log, /ignoring a gateway pause record from another attempt \(owner=999\)/)
    assert.equal(recordLeft, true)
    assert.deepEqual(
      lines
        .slice(0, register)
        .filter(line => line.startsWith('stop:'))
        .sort(),
      ['stop:4242', 'stop:4343']
    )
    assert.match(log, /stopping pid=4242 python\.exe: it still runs from the package being replaced/)
  },
  40_000
)

test.skipIf(!powershell)(
  'a captured PID that another process took over before the stop is left alone',
  (): void => {
    const { lines, log, recordLeft } = runPackageRelease({ gatewayPolls: 1_000_000, drainSeconds: 0, reusedPid: 4343 })
    const register = lines.indexOf('register')

    assert.equal(recordLeft, false, 'this waiter consumes its own record')
    assert.deepEqual(
      lines.slice(0, register).filter(line => line.startsWith('stop:')),
      ['stop:4242']
    )
    assert.match(log, /not stopping pid=4343: it is no longer the cmd\.exe captured before/)
  },
  40_000
)

const LAUNCH_HERMES = 'shell:AppsFolder\\audit-only_e60prshbsznhj!Hermes'

test.skipIf(!powershell)(
  'a staged registration that fails with no fallback descriptor starts Hermes again at once and exits 5',
  (): void => {
    const { lines, log } = runPackageRelease({ gatewayPolls: 0, drainSeconds: 0, noFallback: true, expectStatus: 5 })

    assert.deepEqual(lines, ['register', LAUNCH_HERMES])
    assert.match(log, /the update did not install; starting Hermes again so its gateway returns/)
  },
  40_000
)

test.skipIf(!powershell)(
  'a fallback window that never installs the update starts Hermes again at the deadline, not earlier, and exits 4',
  (): void => {
    const { lines, log, launchedAtMs } = runPackageRelease({
      gatewayPolls: 0,
      drainSeconds: 0,
      neverInstalls: true,
      pollMillis: 5_000,
      expectStatus: 4
    })

    assert.equal(lines[0], 'register')
    assert.match(lines[1] ?? '', /update\.appinstaller$/)
    assert.deepEqual(lines.slice(2), [LAUNCH_HERMES])
    // The waiter's deadline is 300s on its (fake) clock; the fallback window opened at about 0s.
    assert.ok((launchedAtMs ?? 0) >= 295_000, `launched at ${launchedAtMs}ms`)
    assert.match(log, /timed out waiting for the package version to change from 1\.0\.0\.0/)
    assert.match(log, /the update did not install; starting Hermes again so its gateway returns/)
  },
  40_000
)

test.skipIf(!powershell)(
  'an error after Hermes quit starts it again and exits 1',
  (): void => {
    const { lines, log } = runPackageRelease({ gatewayPolls: 0, drainSeconds: 0, failAfterQuit: true, expectStatus: 1 })

    assert.equal(lines.at(-1), LAUNCH_HERMES)
    assert.match(log, /failed:[\s\S]*package query failed after Hermes quit/)
    assert.match(log, /starting Hermes again so its gateway returns/)
  },
  40_000
)

test.skipIf(!powershell)(
  'an error before Hermes quits launches nothing: the app is still running',
  (): void => {
    const { lines, log } = runPackageRelease({
      gatewayPolls: 0,
      drainSeconds: 0,
      failBeforeQuit: true,
      expectStatus: 1
    })

    assert.equal(lines.filter(line => line.startsWith('shell:')).length, 0)
    assert.match(log, /failed:[\s\S]*process query failed while Hermes still runs/)
    assert.doesNotMatch(log, /starting Hermes again/)
  },
  40_000
)

test.skipIf(!powershell)(
  'registration asks Windows to close what still holds the package only after the package was in use',
  (): void => {
    // 0x80073D02 (ERROR_PACKAGES_IN_USE) as the signed HRESULT WinRT reports, then success.
    const { lines, log } = runPackageRelease({
      gatewayPolls: 0,
      drainSeconds: 0,
      registerResults: [0x80073d02 - 2 ** 32, 0]
    })

    assert.deepEqual(lines, ['register:None', 'register:ForceTargetApplicationShutdown', LAUNCH_HERMES])
    assert.match(log, /register attempt=1 options=None fullName=\S+ hr=0x80073D02/)
    assert.match(log, /register attempt=2 options=ForceTargetApplicationShutdown fullName=\S+ hr=0x00000000/)
    assert.doesNotMatch(log, /register attempt=3/)
  },
  40_000
)
