import { spawnSync } from 'node:child_process'
import * as fs from 'node:fs'
import * as os from 'node:os'
import * as path from 'node:path'

import { describe, expect, it } from 'vitest'

import { POWERSHELL_PATH, RELAUNCH_WAITER_SCRIPT } from './relaunch-waiter'

const scriptPath = path.resolve(__dirname, '..', '..', 'scripts', RELAUNCH_WAITER_SCRIPT)
const quote = (value: string) => `'${value.replaceAll("'", "''")}'`

/**
 * A stand-in for the Task Scheduler COM service. It records every task it is given in `record`
 * (JSON) and, when `ready` is true, plays the copy outside the package by writing the ready file the
 * task's arguments name. `New-Object` is the only way the script reaches the scheduler.
 */
function fakeScheduler(record: string, ready: boolean): string {
  return `
$global:schedule = @{ registered = @(); deleted = @(); stopped = @() }
function Save-Schedule { Set-Content -LiteralPath ${quote(record)} -Value ($global:schedule | ConvertTo-Json -Depth 6) }
function New-FakeTask($Definition, $Name) {
  $task = [pscustomobject]@{ Name = $Name; Definition = $Definition }
  $task | Add-Member ScriptMethod Run {
    param($Parameters)
    ${ready ? '' : "throw 'Task Scheduler is unavailable'"}
    $ready = [regex]::Match($this.Definition.Actions.Items[0].Arguments, '-ReadyFile ("[^"]+"|\\S+)').Groups[1].Value.Trim('"')
    Set-Content -LiteralPath $ready -Value 'ready'
  }
  $task | Add-Member ScriptMethod Stop { param($Flags) $global:schedule.stopped += $this.Name; Save-Schedule }
  return $task
}
$global:folder = [pscustomobject]@{}
$global:folder | Add-Member ScriptMethod RegisterTaskDefinition {
  param($Name, $Definition, $Flags, $User, $Password, $LogonType)
  $action = $Definition.Actions.Items[0]
  $global:schedule.registered += [pscustomobject]@{
    name = $Name; flags = $Flags; logonType = $LogonType; principalLogonType = $Definition.Principal.LogonType
    runLevel = $Definition.Principal.RunLevel; path = $action.Path; arguments = $action.Arguments
    deleteExpired = $Definition.Settings.DeleteExpiredTaskAfter
  }
  Save-Schedule
  return (New-FakeTask $Definition $Name)
}
$global:folder | Add-Member ScriptMethod GetTask { param($Name) return (New-FakeTask $null $Name) }
$global:folder | Add-Member ScriptMethod DeleteTask { param($Name, $Flags) $global:schedule.deleted += $Name; Save-Schedule }
function New-FakeCollection($Shape) {
  $collection = [pscustomobject]@{ Items = [System.Collections.ArrayList]::new(); Shape = $Shape }
  $collection | Add-Member ScriptMethod Create { param($Type) $item = & $this.Shape; $null = $this.Items.Add($item); return $item }
  return $collection
}
$global:service = [pscustomobject]@{}
$global:service | Add-Member ScriptMethod Connect { }
$global:service | Add-Member ScriptMethod GetFolder { param($Path) return $global:folder }
$global:service | Add-Member ScriptMethod NewTask {
  param($Flags)
  return [pscustomobject]@{
    RegistrationInfo = [pscustomobject]@{ Description = '' }
    Principal = [pscustomobject]@{ LogonType = 0; RunLevel = 1 }
    Settings = [pscustomobject]@{
      DisallowStartIfOnBatteries = $true; StopIfGoingOnBatteries = $true; MultipleInstances = 0; Hidden = $false
      ExecutionTimeLimit = ''; DeleteExpiredTaskAfter = ''
    }
    Triggers = (New-FakeCollection { [pscustomobject]@{ StartBoundary = ''; EndBoundary = '' } })
    Actions = (New-FakeCollection { [pscustomobject]@{ Path = ''; Arguments = ''; WorkingDirectory = '' } })
  }
}
function global:New-Object {
  param([Parameter(Position = 0)][string]$TypeName, [Parameter(Position = 1)][object[]]$ArgumentList, [string]$ComObject)
  if ($ComObject -eq 'Schedule.Service') { return $global:service }
  if ($ComObject) { throw "unexpected COM object $ComObject" }
  if ($ArgumentList) { return Microsoft.PowerShell.Utility\\New-Object -TypeName $TypeName -ArgumentList $ArgumentList }
  return Microsoft.PowerShell.Utility\\New-Object -TypeName $TypeName
}
`
}

/** Clock, parent process and package stubs: the parent exits after six polls, then the version moves. */
function fakePackageWorld(activation: string): string {
  return `
$global:checks = 0
$global:birth = Get-Date
$global:clock = $global:birth
function Get-Date { return $global:clock }
function Start-Sleep { param($Milliseconds); $global:clock = $global:clock.AddSeconds(1) }
function Get-Process {
  param($Id, $ErrorAction)
  $global:checks++
  if ($global:checks -le 6) { return [pscustomobject]@{ StartTime = $global:birth } }
  return $null
}
function Get-AppxPackage {
  param($Name)
  return [pscustomobject]@{ Version = $(if ($global:checks -gt 6) { '2.0.0.0' } else { '1.0.0.0' }); PackageFamilyName = 'audit-only' }
}
function Get-AppxPackageManifest {
  return [pscustomobject]@{ Package = [pscustomobject]@{ Applications = [pscustomobject]@{ Application = [pscustomobject]@{ Id = 'Hermes' } } } }
}
function Get-CimInstance { return @() }
function Start-Process {
  param($FilePath)
  if ($global:checks -le 6) { throw 'parent is still alive' }
  Add-Content -LiteralPath ${quote(activation)} -Value $FilePath
}
$birthMs = ([DateTimeOffset]$global:birth).ToUnixTimeMilliseconds()
`
}

function runWrapper(root: string, body: string) {
  const wrapper = path.join(root, 'run.ps1')
  fs.writeFileSync(wrapper, body, 'utf8')

  return spawnSync(POWERSHELL_PATH, ['-NoProfile', '-NonInteractive', '-File', wrapper], {
    cwd: root,
    encoding: 'utf8',
    env: { ...process.env, TEMP: root, TMP: root },
    windowsHide: true,
    timeout: 60_000
  })
}

interface ScheduledTaskRecord {
  name: string
  logonType: number
  principalLogonType: number
  runLevel: number
  path: string
  arguments: string
  deleteExpired: string
}

interface Schedule {
  registered: ScheduledTaskRecord[]
  deleted: string[]
  stopped: string[]
}

function readSchedule(record: string): Schedule {
  if (!fs.existsSync(record)) {
    return { registered: [], deleted: [], stopped: [] }
  }

  const raw = JSON.parse(fs.readFileSync(record, 'utf8').replace(/^\uFEFF/, ''))
  const list = (value: unknown) => (value == null ? [] : Array.isArray(value) ? value : [value])

  return { registered: list(raw.registered), deleted: list(raw.deleted), stopped: list(raw.stopped) }
}

describe.skipIf(process.platform !== 'win32')('real PowerShell waiter control flow', () => {
  it.each([false, true])(
    'activates only after parent exit and package change (%s)',
    unavailable => {
      const root = fs.mkdtempSync(path.join(os.tmpdir(), 'relaunch-control-'))
      const ready = path.join(root, 'ready.txt')
      const activation = path.join(root, 'activation.txt')
      const wrapper = path.join(root, 'run.ps1')

      fs.writeFileSync(
        wrapper,
        `${fakeScheduler(path.join(root, 'schedule.json'), false)}
$global:checks = 0
$global:birth = Get-Date
$global:clock = $global:birth
function Get-Date { return $global:clock }
function Start-Sleep { param($Milliseconds); $global:clock = $global:clock.AddSeconds(1) }
function Get-Process {
  param($Id, $ErrorAction)
  $global:checks++
  if ($global:checks -le 6) { return [pscustomobject]@{ StartTime = $global:birth } }
  return $null
}
function Get-AppxPackage {
  param($Name)
  ${unavailable ? 'return $null' : "return [pscustomobject]@{ Version = $(if ($global:checks -gt 6) { '2.0.0.0' } else { '1.0.0.0' }); PackageFamilyName = 'audit-only' }"}
}
function Get-AppxPackageManifest {
  return [pscustomobject]@{ Package = [pscustomobject]@{ Applications = [pscustomobject]@{ Application = [pscustomobject]@{ Id = 'Hermes' } } } }
}
function Start-Process {
  param($FilePath)
  if ($global:checks -le 6) { throw 'parent is still alive' }
  Set-Content -LiteralPath ${quote(activation)} -Value $FilePath
}
$birthMs = ([DateTimeOffset]$global:birth).ToUnixTimeMilliseconds()
& ${quote(scriptPath)} -ProcessId $PID -ProcessStartTimeMs $birthMs -IdentityName audit-only -ReadyFile ${quote(ready)} -TimeoutSeconds 10 -PollMillis 1
exit $LASTEXITCODE
`,
        'utf8'
      )

      try {
        const result = spawnSync(POWERSHELL_PATH, ['-NoProfile', '-NonInteractive', '-File', wrapper], {
          cwd: root,
          encoding: 'utf8',
          windowsHide: true,
          timeout: 30_000
        })

        expect(result.status, result.stdout + result.stderr).toBe(unavailable ? 2 : 0)
        expect(fs.existsSync(ready)).toBe(false)
        expect(fs.existsSync(activation)).toBe(!unavailable)

        if (!unavailable) {
          expect(fs.readFileSync(activation, 'utf8').trim()).toBe('shell:AppsFolder\\audit-only!Hermes')
        }
      } finally {
        fs.rmSync(root, { recursive: true, force: true })
      }
    },
    40_000
  )

  it('tags every line of a multi-line script error with its attempt', () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'relaunch-log-'))
    const wrapper = path.join(root, 'run.ps1')

    fs.writeFileSync(
      wrapper,
      `
function Get-AppxPackage { throw "first line\`nsecond line\`nthird line" }
& ${quote(scriptPath)} -ProcessId $PID -ProcessStartTimeMs 1 -IdentityName audit-only -ReadyFile ${quote(path.join(root, 'ready.txt'))} -TimeoutSeconds 10
exit $LASTEXITCODE
`,
      'utf8'
    )

    try {
      const result = spawnSync(POWERSHELL_PATH, ['-NoProfile', '-NonInteractive', '-File', wrapper], {
        cwd: root,
        encoding: 'utf8',
        env: { ...process.env, TEMP: root, TMP: root },
        windowsHide: true,
        timeout: 30_000
      })

      expect(result.status, result.stdout + result.stderr).toBe(1)

      const lines = fs
        .readFileSync(path.join(root, 'hermes-relaunch-waiter.log'), 'utf8')
        .split('\n')
        .filter(line => line.trim())

      expect(lines.some(line => line.includes('third line'))).toBe(true)
      expect(lines.every(line => line.includes(`[${path.basename(root)}]`))).toBe(true)
    } finally {
      fs.rmSync(root, { recursive: true, force: true })
    }
  }, 40_000)
  // v1.0.3 shipped the swap inside the waiter. The packaged app starts the waiter, so Windows ran it in
  // the old package's container: registration answered 0x80073D02 and its forced retry killed the
  // waiter itself, so the update installed and nothing reopened Hermes.
  it('hands the swap to a copy outside the package once the app has quit, and does not swap itself', () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'relaunch-handoff-'))
    const stage = fs.mkdtempSync(path.join(root, 'hermes-relaunch-'))
    const record = path.join(root, 'schedule.json')
    const activation = path.join(root, 'activation.txt')

    try {
      const result = runWrapper(
        root,
        `${fakePackageWorld(activation)}${fakeScheduler(record, true)}
& ${quote(scriptPath)} -ProcessId $PID -ProcessStartTimeMs $birthMs -IdentityName audit-only -ReadyFile ${quote(path.join(stage, 'ready.txt'))} -TimeoutSeconds 600 -PollMillis 1 -StagedPackageFullName 'audit-only_2.0.0.0_x64__audit-only' -FallbackInstallerFile 'C:\\Some Dir\\update.appinstaller'
exit $LASTEXITCODE
`
      )
      const schedule = readSchedule(record)

      expect(result.status, result.stdout + result.stderr).toBe(0)
      // The copy swaps and relaunches; this waiter must not.
      expect(fs.existsSync(activation)).toBe(false)
      expect(schedule.registered).toHaveLength(1)

      const [task] = schedule.registered
      expect(task.name).toMatch(/^HermesUpdateRelaunch-hermes-relaunch-[0-9a-f]{12}$/)
      // The signed-in user's interactive session, without elevation.
      expect(task.logonType).toBe(3)
      expect(task.principalLogonType).toBe(3)
      expect(task.runLevel).toBe(0)
      expect(task.deleteExpired).toBe('PT0S')
      // PowerShell's own -WindowStyle Hidden still flashes a console window.
      expect(path.basename(task.path).toLowerCase()).toBe('conhost.exe')
      expect(task.arguments).toMatch(/^--headless \S*\\powershell\.exe -NoProfile /i)
      expect(task.arguments).toContain(' -Swap ')
      expect(task.arguments).toMatch(/ -ProcessId \d+ /)
      expect(task.arguments).toContain(' -StagedPackageFullName audit-only_2.0.0.0_x64__audit-only')
      expect(task.arguments).toContain(' -FallbackInstallerFile "C:\\Some Dir\\update.appinstaller"')

      const copy = /-File (?:"([^"]+)"|(\S+))/.exec(task.arguments)
      const copyPath = copy?.[1] ?? copy?.[2] ?? ''
      expect(path.basename(path.dirname(copyPath))).toBe(task.name.replace('HermesUpdateRelaunch-', ''))
      expect(fs.readFileSync(copyPath, 'utf8')).toBe(fs.readFileSync(scriptPath, 'utf8'))
      // A handed-off swap keeps its task: the copy removes it when it finishes.
      expect(schedule.deleted).toEqual([])
    } finally {
      fs.rmSync(root, { recursive: true, force: true })
    }
  }, 60_000)

  it('finishes the swap itself when no copy outside the package can start', () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'relaunch-handoff-fail-'))
    const record = path.join(root, 'schedule.json')
    const activation = path.join(root, 'activation.txt')

    try {
      const result = runWrapper(
        root,
        `${fakePackageWorld(activation)}${fakeScheduler(record, false)}
& ${quote(scriptPath)} -ProcessId $PID -ProcessStartTimeMs $birthMs -IdentityName audit-only -ReadyFile ${quote(path.join(root, 'ready.txt'))} -TimeoutSeconds 600 -PollMillis 1
exit $LASTEXITCODE
`
      )
      const schedule = readSchedule(record)

      expect(result.status, result.stdout + result.stderr).toBe(0)
      expect(fs.readFileSync(activation, 'utf8').trim()).toBe('shell:AppsFolder\\audit-only!Hermes')
      expect(schedule.registered).toHaveLength(1)
      expect(schedule.stopped).toEqual([schedule.registered[0].name])
      expect(schedule.deleted).toEqual([schedule.registered[0].name])
      // The copy's stage dir is gone again.
      const stages = fs.readdirSync(root, { withFileTypes: true }).filter(entry => entry.isDirectory())
      expect(stages.map(entry => entry.name)).toEqual([])
    } finally {
      fs.rmSync(root, { recursive: true, force: true })
    }
  }, 60_000)

  // Stopping the task ends conhost.exe only: a copy left running would swap a second time.
  it('stops the copy it started, and nothing else, before finishing the swap itself', () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'relaunch-handoff-stop-'))
    const activation = path.join(root, 'activation.txt')
    const stopped = path.join(root, 'stopped.txt')

    try {
      const result = runWrapper(
        root,
        `${fakePackageWorld(activation)}${fakeScheduler(path.join(root, 'schedule.json'), false)}
$global:parentProcess = \${function:Get-Process}
function Get-Process {
  param($Id, $ErrorAction)
  if ($Id -in 5150, 5151) { return [pscustomobject]@{ Id = $Id; StartTime = $global:birth } }
  return (& $global:parentProcess -Id $Id)
}
function Get-CimInstance {
  if (-not $global:schedule.registered.Count) { return @() }
  $copy = $global:schedule.registered[0].arguments
  return @(
    [pscustomobject]@{ ProcessId = 5150; Name = 'powershell.exe'; ExecutablePath = ''; CommandLine = $copy; CreationDate = $global:birth },
    [pscustomobject]@{ ProcessId = 5151; Name = 'powershell.exe'; ExecutablePath = ''; CommandLine = 'powershell.exe -File other.ps1'; CreationDate = $global:birth }
  )
}
function Stop-Process {
  param($InputObject, [switch]$Force, $ErrorAction)
  Add-Content -LiteralPath ${quote(stopped)} -Value $InputObject.Id
}
& ${quote(scriptPath)} -ProcessId $PID -ProcessStartTimeMs $birthMs -IdentityName audit-only -ReadyFile ${quote(path.join(root, 'ready.txt'))} -TimeoutSeconds 600 -PollMillis 1
exit $LASTEXITCODE
`
      )

      expect(result.status, result.stdout + result.stderr).toBe(0)
      expect(fs.readFileSync(stopped, 'utf8').trim().split(/\r?\n/)).toEqual(['5150'])
      expect(fs.readFileSync(activation, 'utf8').trim()).toBe('shell:AppsFolder\\audit-only!Hermes')
    } finally {
      fs.rmSync(root, { recursive: true, force: true })
    }
  }, 60_000)

  it('as the copy outside the package, relaunches after the waiter exits and removes its own task', () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'relaunch-swap-'))
    const stage = fs.mkdtempSync(path.join(root, 'hermes-relaunch-'))
    const record = path.join(root, 'schedule.json')
    const activation = path.join(root, 'activation.txt')

    try {
      const result = runWrapper(
        root,
        `${fakePackageWorld(activation)}${fakeScheduler(record, true)}
& ${quote(scriptPath)} -Swap -ProcessId $PID -ProcessStartTimeMs $birthMs -IdentityName audit-only -ReadyFile ${quote(path.join(stage, 'ready.txt'))} -TimeoutSeconds 600 -PollMillis 1
exit $LASTEXITCODE
`
      )
      const schedule = readSchedule(record)

      expect(result.status, result.stdout + result.stderr).toBe(0)
      expect(fs.readFileSync(activation, 'utf8').trim()).toBe('shell:AppsFolder\\audit-only!Hermes')
      // The copy never hands off again.
      expect(schedule.registered).toEqual([])
      expect(schedule.deleted).toEqual([`HermesUpdateRelaunch-${path.basename(stage)}`])
    } finally {
      fs.rmSync(root, { recursive: true, force: true })
    }
  }, 60_000)
})
