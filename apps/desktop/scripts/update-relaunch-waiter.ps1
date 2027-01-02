# Wait outside the package until the original app exits and Windows publishes its update.
param(
  [Parameter(Mandatory = $true)][int]$ProcessId,
  [Parameter(Mandatory = $true)][long]$ProcessStartTimeMs,
  [Parameter(Mandatory = $true)][string]$IdentityName,
  [Parameter(Mandatory = $true)][string]$ReadyFile,
  [int]$TimeoutSeconds = 900,
  [int]$PollMillis = 500,
  [string]$StagedPackageFullName = '',
  [string]$FallbackInstallerFile = '',
  # Written by hermes_cli.windows_package_update_gateways while the app quits: the gateways from
  # this package that accepted the update pause and are draining their work.
  [string]$GatewayPauseRecord = '',
  # How long a paused gateway may keep finishing its work before the swap stops it.
  [int]$GatewayDrainSeconds = 600,
  # How long anything else left in the package (Electron helpers) gets to exit on its own.
  [int]$PackageExitGraceSeconds = 10,
  # Set on the copy this script hands the swap to (Start-SwapOutsidePackage). That copy runs outside the
  # old package; -ProcessId then names the waiter that handed over, not the app.
  [switch]$Swap,
  # How long the waiter inside the package waits for that copy to report ready.
  [int]$SwapHandshakeSeconds = 30
)

# The parent runs this detached with no stdio, so this file is the only record of why it gave up.
# It is shared across attempts: lines carry the stage dir name so the parent can pick out its own,
# and it restarts when it passes 64KB so it cannot grow without bound.
$LogFile = Join-Path $env:TEMP 'hermes-relaunch-waiter.log'
$Attempt = Split-Path -Leaf (Split-Path -Parent $ReadyFile)
$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
try { if ((Test-Path -LiteralPath $LogFile) -and (Get-Item -LiteralPath $LogFile).Length -gt 65536) { Remove-Item -LiteralPath $LogFile -Force } } catch {}
function Write-WaiterLog([string]$Message) {
  # Tag every physical line: a multi-line error (message, location, details) must survive the parent's attempt filter.
  try {
    $stamp = Get-Date -Format o
    $lines = @($Message -split '\r?\n' | Where-Object { $_.Trim() })
    if (-not $lines) { return }
    $text = ($lines | ForEach-Object { '{0} [{1}] pid={2} {3}' -f $stamp, $script:Attempt, $PID, $_ }) -join "`n"
    [IO.File]::AppendAllText($script:LogFile, $text + "`n", $script:Utf8NoBom)
  } catch {}
}

# Hermes has quit and its gateway was drained or stopped, but the update did not install: start the
# installed app again so its normal startup brings the gateway back (gateway ensure). Best effort.
function Start-HermesAgain {
  Write-WaiterLog 'the update did not install; starting Hermes again so its gateway returns'
  try { Start-Process "shell:AppsFolder\$($script:familyName)!$($script:appId)" }
  catch { Write-WaiterLog ('could not start Hermes again: ' + ($_ | Out-String).Trim()) }
}

# The waiter is started by the packaged app, so Windows runs it inside the old package's Desktop AppX
# container, with the package's identity. Windows counts it as the app still running: registration of
# the new version answers 0x80073D02 and its ForceTargetApplicationShutdown retry terminates this
# waiter with the rest of the package, after which nothing reopens Hermes. So once the app has quit,
# the swap and the relaunch move to a copy that Task Scheduler starts: the service creates that
# process from the user's own sign-in token, outside the container and outside every job of ours.
function Get-SwapTaskName([string]$StageName) { return "HermesUpdateRelaunch-$StageName" }

# Quote one argument the way CommandLineToArgvW reads it back.
function ConvertTo-CommandLineArgument([string]$Value) {
  if ($Value -and $Value -notmatch '[\s"]') { return $Value }
  return '"' + (($Value -replace '(\\*)"', '$1$1\"') -replace '(\\+)$', '$1$1') + '"'
}

function Start-OutsideTask([string]$Name, [string]$Executable, [string]$Arguments, [int]$LifetimeSeconds) {
  $service = New-Object -ComObject Schedule.Service
  $service.Connect()
  $definition = $service.NewTask(0)
  $definition.RegistrationInfo.Description = 'Finishes a Hermes update outside the old package and reopens Hermes. Removes itself.'
  $definition.Principal.LogonType = 3  # TASK_LOGON_INTERACTIVE_TOKEN: the signed-in user, on their desktop
  $definition.Principal.RunLevel = 0   # TASK_RUNLEVEL_LUA
  $settings = $definition.Settings
  $settings.DisallowStartIfOnBatteries = $false
  $settings.StopIfGoingOnBatteries = $false
  $settings.MultipleInstances = 2      # TASK_INSTANCES_IGNORE_NEW
  $settings.Hidden = $true
  $settings.ExecutionTimeLimit = "PT$($LifetimeSeconds + 120)S"
  # Started by Run() below only: a one-time trigger already in the past never fires. Its end lets
  # Task Scheduler delete the task by itself if the copy cannot.
  $now = Get-Date
  $trigger = $definition.Triggers.Create(1)  # TASK_TRIGGER_TIME
  $trigger.StartBoundary = $now.AddMinutes(-1).ToString('s')
  $trigger.EndBoundary = $now.AddSeconds($LifetimeSeconds + 300).ToString('s')
  $settings.DeleteExpiredTaskAfter = 'PT0S'
  $action = $definition.Actions.Create(0)  # TASK_ACTION_EXEC
  $action.Path = $Executable
  $action.Arguments = $Arguments
  $action.WorkingDirectory = $env:TEMP
  # 6 = TASK_CREATE_OR_UPDATE; no user and logon type 3 = the calling user's interactive session.
  $task = $service.GetFolder('\').RegisterTaskDefinition($Name, $definition, 6, $null, $null, 3)
  $null = $task.Run($null)
}

# Stop a copy that never reported ready, then drop its task. Best effort.
function Remove-OutsideTask([string]$Name, [switch]$Stop) {
  try {
    $service = New-Object -ComObject Schedule.Service
    $service.Connect()
    $folder = $service.GetFolder('\')
    if ($Stop) { try { $folder.GetTask($Name).Stop(0) } catch {} }
    $folder.DeleteTask($Name, 0)
  } catch {}
}

# Stopping the task ends only its conhost.exe; the PowerShell inside it keeps running and would swap a
# second time. Its command line names the copy, whose stage dir is unique to this attempt. Best effort.
function Stop-SwapCopy([string]$Copy) {
  try {
    $left = @(Get-CimInstance -ClassName Win32_Process | Where-Object { $_.ProcessId -ne $PID -and ([string]$_.CommandLine).Contains($Copy) })
    foreach ($process in $left) { Stop-CapturedProcess $process 'the copy outside the package did not take over the swap' }
  } catch { Write-WaiterLog ('could not stop the copy outside the package: ' + ($_ | Out-String).Trim()) }
}

# Hand the swap and the relaunch to a copy outside the package. $true once that copy reported ready;
# $false (after stopping it) when it cannot be started, so this waiter finishes the swap as before.
function Start-SwapOutsidePackage {
  $stage = 'hermes-relaunch-' + [guid]::NewGuid().ToString('N').Substring(0, 12)
  $dir = Join-Path $env:TEMP $stage
  $taskName = Get-SwapTaskName $stage
  $started = $false
  try {
    $null = New-Item -ItemType Directory -Path $dir
    $copy = Join-Path $dir (Split-Path -Leaf $PSCommandPath)
    Copy-Item -LiteralPath $PSCommandPath -Destination $copy
    $ready = Join-Path $dir 'ready.txt'
    $self = [Diagnostics.Process]::GetCurrentProcess()
    $remaining = [math]::Max(120, [int]($deadline - (Get-Date)).TotalSeconds)
    # -WindowStyle Hidden applies only after PowerShell's console window is on screen, so the task
    # starts it under a headless console host, which never opens one.
    $argv = @(
      '--headless', $self.MainModule.FileName,
      '-NoProfile', '-NonInteractive', '-WindowStyle', 'Hidden', '-ExecutionPolicy', 'Bypass', '-File', $copy, '-Swap',
      '-ProcessId', $PID, '-ProcessStartTimeMs', ([DateTimeOffset]$self.StartTime).ToUnixTimeMilliseconds(),
      '-IdentityName', $IdentityName, '-ReadyFile', $ready, '-TimeoutSeconds', $remaining, '-PollMillis', $PollMillis
    )
    if ($StagedPackageFullName) { $argv += @('-StagedPackageFullName', $StagedPackageFullName) }
    if ($FallbackInstallerFile) { $argv += @('-FallbackInstallerFile', $FallbackInstallerFile) }
    $line = ($argv | ForEach-Object { ConvertTo-CommandLineArgument ([string]$_) }) -join ' '
    $started = $true
    Start-OutsideTask $taskName (Join-Path ([Environment]::SystemDirectory) 'conhost.exe') $line $remaining
    $handshakeEnd = (Get-Date).AddSeconds($SwapHandshakeSeconds)
    while (-not (Test-Path -LiteralPath $ready)) {
      if ((Get-Date) -ge $handshakeEnd) { throw "the copy did not report ready within ${SwapHandshakeSeconds}s" }
      Start-Sleep -Milliseconds $PollMillis
    }
    Write-WaiterLog "handed the swap and relaunch to task $taskName [$stage], which runs outside the package"
    return $true
  } catch {
    Write-WaiterLog ('could not hand the swap to a process outside the package; finishing it here: ' + ($_ | Out-String).Trim())
    if ($started) {
      Remove-OutsideTask $taskName -Stop
      Stop-SwapCopy $copy
    }
    Remove-Item -LiteralPath $dir -Recurse -Force -ErrorAction SilentlyContinue
    return $false
  }
}

# The WinRT setup and the single registration call, kept apart from the retry policy below.
function New-PackageRegistrar {
  Add-Type -AssemblyName System.Runtime.WindowsRuntime
  $asTaskProg = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperationWithProgress`2'
  })[0]
  if (-not $asTaskProg) { throw 'WinRT IAsyncOperationWithProgress AsTask projection unavailable' }

  $null = [Windows.Management.Deployment.PackageManager, Windows.Management.Deployment, ContentType = WindowsRuntime]
  $null = [Windows.Management.Deployment.DeploymentOptions, Windows.Management.Deployment, ContentType = WindowsRuntime]
  $null = [Windows.Management.Deployment.DeploymentResult, Windows.Management.Deployment, ContentType = WindowsRuntime]
  $null = [Windows.Management.Deployment.DeploymentProgress, Windows.Management.Deployment, ContentType = WindowsRuntime]
  return [pscustomobject]@{
    Manager = New-Object Windows.Management.Deployment.PackageManager
    AsTask = $asTaskProg.MakeGenericMethod(
      [Windows.Management.Deployment.DeploymentResult],
      [Windows.Management.Deployment.DeploymentProgress]
    )
  }
}

function Invoke-PackageRegistration($Registrar, [string]$FullName, [string]$Options) {
  $op = $Registrar.Manager.RegisterPackageByFullNameAsync($FullName, $null, [Windows.Management.Deployment.DeploymentOptions]$Options)
  $task = $Registrar.AsTask.Invoke($null, @($op))
  $task.Wait(-1) | Out-Null
  return $task.Result
}

function Register-StagedPackage([string]$FullName) {
  $registrar = New-PackageRegistrar
  $options = 'None'

  # Electron helper children can exit briefly after the main PID disappears;
  # retry ERROR_PACKAGES_IN_USE (0x80073D02) before giving up.
  for ($regTry = 1; $regTry -le 5; $regTry++) {
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $hr = 0
    $errText = ''
    try {
      $res = Invoke-PackageRegistration $registrar $FullName $options
      $sw.Stop()
      $hr = if ($res.ExtendedErrorCode) { $res.ExtendedErrorCode.HResult } else { 0 }
      $errText = [string]$res.ErrorText
    } catch {
      $sw.Stop()
      $ex = $_.Exception
      while ($ex.InnerException) { $ex = $ex.InnerException }
      $hr = $ex.HResult
      $errText = [string]$ex.Message
    }

    $hrHex = '0x{0:X8}' -f ($hr -band 0xFFFFFFFF)
    Write-WaiterLog "register attempt=$regTry options=$options fullName=$FullName hr=$hrHex sec=$([math]::Round($sw.Elapsed.TotalSeconds, 2)) err=$errText"
    if ($hr -eq 0) { return $true }
    if ($hrHex -ne '0x80073D02' -or $regTry -eq 5) { return $false }
    # Paused gateways have had their drain window by now, so Windows itself closes whatever still holds
    # the package, including processes that carry its identity from outside its folder.
    $options = 'ForceTargetApplicationShutdown'
    Start-Sleep -Seconds 1
  }
  return $false
}

# The gateways this attempt's app paused, by pid. Only a record the quitting app wrote for this
# waiter counts: one left by an earlier attempt names gateways nobody asked to drain. Only this
# waiter's own record is consumed; any other is left for the attempt it belongs to.
function Read-PausedGateways {
  if (-not $GatewayPauseRecord -or -not (Test-Path -LiteralPath $GatewayPauseRecord)) { return @() }
  try {
    $written = (Get-Item -LiteralPath $GatewayPauseRecord).LastWriteTimeUtc
    $record = [IO.File]::ReadAllText($GatewayPauseRecord) | ConvertFrom-Json
  } catch {
    Write-WaiterLog ('could not read the gateway pause record: ' + ($_ | Out-String).Trim())
    return @()
  }
  if ([int]$record.owner_pid -ne $ProcessId -or $written -lt $script:StartedUtc.AddSeconds(-2)) {
    Write-WaiterLog "ignoring a gateway pause record from another attempt (owner=$($record.owner_pid))"
    return @()
  }
  Remove-Item -LiteralPath $GatewayPauseRecord -Force -ErrorAction SilentlyContinue
  return @($record.gateways | Where-Object { $_.paused } | ForEach-Object { [int]$_.pid })
}

# Stop a process captured in an earlier snapshot only while its PID still names that process. The
# open handle Get-Process returns keeps the PID from being reused between the birth check and the stop.
function Stop-CapturedProcess($Captured, [string]$Why) {
  $live = Get-Process -Id $Captured.ProcessId -ErrorAction SilentlyContinue
  $born = $null
  if ($live) { try { $born = $live.StartTime } catch { $born = $null } }
  if ($null -eq $born -or [math]::Abs(($born - $Captured.CreationDate).TotalMilliseconds) -gt 16) {
    if ($live) { Write-WaiterLog "not stopping pid=$($Captured.ProcessId): it is no longer the $($Captured.Name) captured before ($Why)" }
    return
  }
  Write-WaiterLog "stopping pid=$($Captured.ProcessId) $($Captured.Name): $Why ($($Captured.ExecutablePath))"
  Stop-Process -InputObject $live -Force -ErrorAction SilentlyContinue
}

# Windows replaces a package only once nothing runs from it: registering the new version fails with
# ERROR_PACKAGES_IN_USE (0x80073D02, "Running apps: {...}") and App Installer cannot finish either.
# Hermes has quit by now, but the local gateway it started runs from the payload inside this package
# and outlives the app by design. The app asked that gateway to drain and exit (pause-for-update:
# restart when idle), so a paused gateway gets its drain window to finish in-flight turns, cron runs
# and messaging; anything else from the package gets a short grace. Only what still runs from the
# old package after that is stopped, with its descendants. The new version's first launch starts
# the gateway again (gateway ensure).
function Wait-PackageRelease([string]$InstallLocation, [int[]]$Paused) {
  if (-not $InstallLocation) { return }
  $prefix = $InstallLocation.TrimEnd('\') + '\'
  $now = Get-Date
  $graceEnd = $now.AddSeconds($PackageExitGraceSeconds)
  # The swap itself needs the tail of the waiter's deadline.
  $drainEnd = @($now.AddSeconds($GatewayDrainSeconds), $deadline.AddSeconds(-60)) | Sort-Object | Select-Object -First 1
  $report = $now
  $wasDraining = $false
  while ($true) {
    $all = @(Get-CimInstance -ClassName Win32_Process)
    $roots = @($all | Where-Object { $_.ProcessId -ne $PID -and $_.ExecutablePath -and ([string]$_.ExecutablePath).StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase) })
    if (-not $roots.Count) { return }
    $draining = @($roots | Where-Object { $Paused -contains [int]$_.ProcessId })
    $now = Get-Date
    # A gateway's own children may need a moment once it has exited.
    if ($wasDraining -and -not $draining.Count) { $graceEnd = $now.AddSeconds($PackageExitGraceSeconds) }
    $wasDraining = [bool]$draining.Count
    if ($now -ge $(if ($draining.Count) { $drainEnd } else { $graceEnd })) { break }
    if ($draining.Count -and $now -ge $report) {
      $left = [math]::Max(0, [int]($drainEnd - $now).TotalSeconds)
      Write-WaiterLog "waiting up to ${left}s for paused gateway pid=$(($draining | ForEach-Object { $_.ProcessId }) -join ',') to finish its work and exit"
      $report = $now.AddSeconds(30)
    }
    Start-Sleep -Milliseconds $PollMillis
  }
  $doomed = @{}
  $queue = [Collections.Generic.Queue[object]]::new()
  foreach ($root in $roots) { $doomed[[int]$root.ProcessId] = $root; $queue.Enqueue($root) }
  while ($queue.Count) {
    $parent = $queue.Dequeue()
    # A child is born after its parent; an older process only reuses a dead parent's PID.
    foreach ($child in @($all | Where-Object { $_.ParentProcessId -eq $parent.ProcessId -and $_.ProcessId -ne $PID -and -not $doomed.ContainsKey([int]$_.ProcessId) -and $_.CreationDate -ge $parent.CreationDate })) {
      $doomed[[int]$child.ProcessId] = $child
      $queue.Enqueue($child)
    }
  }
  foreach ($process in $doomed.Values) {
    $why = if ($Paused -contains [int]$process.ProcessId) { 'the paused gateway did not exit within its drain window' } else { 'it still runs from the package being replaced' }
    Stop-CapturedProcess $process $why
  }
}

# The copy outside the package starts after the app has quit.
$appQuit = [bool]$Swap
try {
  $ErrorActionPreference = 'Stop'
  $StartedUtc = (Get-Date).ToUniversalTime()
  Write-WaiterLog "start: parent=$ProcessId identity=$IdentityName timeout=${TimeoutSeconds}s staged=$StagedPackageFullName swap=$([bool]$Swap)"
  $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
  $package = Get-AppxPackage -Name $IdentityName | Select-Object -First 1
  if (-not $package) { Write-WaiterLog "no package named $IdentityName"; exit 2 }
  $appId = (Get-AppxPackageManifest $package).Package.Applications.Application.Id | Select-Object -First 1
  if (-not $appId) { Write-WaiterLog "package $($package.PackageFullName) has no application id"; exit 2 }
  $fromVersion = $package.Version
  $installLocation = [string]$package.InstallLocation
  $familyName = $package.PackageFamilyName
  if ($StagedPackageFullName) {
    $publisherId = $familyName.Substring($familyName.LastIndexOf('_') + 1)
    if (-not $StagedPackageFullName.StartsWith("${IdentityName}_", [StringComparison]::OrdinalIgnoreCase) -or
        -not $StagedPackageFullName.EndsWith("_${publisherId}", [StringComparison]::OrdinalIgnoreCase)) {
      Write-WaiterLog "staged full name $StagedPackageFullName does not match $IdentityName / $familyName"
      exit 2
    }
  }
  Set-Content -LiteralPath $ReadyFile -Value "$fromVersion|$familyName|$appId"
  Write-WaiterLog "ready: from=$fromVersion family=$familyName app=$appId"

  while ($true) {
    $parent = Get-Process -Id $ProcessId -ErrorAction SilentlyContinue
    if (-not $parent) { break }
    # Compare absolute birth times. Process age changes on every poll. A birth this process may not
    # read (the copy outside the package runs without elevation) leaves the pid itself to decide.
    $birthMs = $ProcessStartTimeMs
    try { $birthMs = ([DateTimeOffset]$parent.StartTime).ToUnixTimeMilliseconds() } catch {}
    if ([Math]::Abs($birthMs - $ProcessStartTimeMs) -gt 3000) { break }
    if ((Get-Date) -gt $deadline) {
      Write-WaiterLog 'timed out waiting for the parent to exit'
      if ($Swap) { Start-HermesAgain }
      exit 3
    }
    Start-Sleep -Milliseconds $PollMillis
  }
  $appQuit = $true

  if (-not $Swap) {
    # Best effort: a failed process query must not cost the swap its own attempt.
    try { Wait-PackageRelease $installLocation (Read-PausedGateways) }
    catch { Write-WaiterLog ('could not release the old package: ' + ($_ | Out-String).Trim()) }
    # This waiter would be killed by the swap it starts; a copy outside the package survives it.
    if (Start-SwapOutsidePackage) { exit 0 }
  }

  if ($StagedPackageFullName) {
    # Hermes has already quit: a registration that throws must still reach the descriptor fallback.
    try { $registered = Register-StagedPackage $StagedPackageFullName }
    catch { Write-WaiterLog ('staged registration threw: ' + ($_ | Out-String).Trim()); $registered = $false }
    if (-not $registered) {
      if ($FallbackInstallerFile -and (Test-Path -LiteralPath $FallbackInstallerFile)) {
        Write-WaiterLog "staged registration failed; falling back to App Installer descriptor $FallbackInstallerFile"
        Start-Process -FilePath $FallbackInstallerFile
      } else {
        Write-WaiterLog 'staged registration failed and no fallback descriptor is available'
        Start-HermesAgain
        exit 5
      }
    }
  }

  while ((Get-Date) -le $deadline) {
    $current = Get-AppxPackage -Name $IdentityName | Select-Object -First 1
    if ($current -and $current.Version -ne $fromVersion -and $current.PackageFamilyName -eq $familyName) {
      Write-WaiterLog "package is now $($current.Version); launching"
      Start-Process "shell:AppsFolder\$familyName!$appId"
      Write-WaiterLog 'launched'
      exit 0
    }
    Start-Sleep -Milliseconds $PollMillis
  }
  # Only at the deadline: a running app would block an App Installer window the user may still be using.
  Write-WaiterLog "timed out waiting for the package version to change from $fromVersion"
  Start-HermesAgain
  exit 4
} catch {
  Write-WaiterLog ('failed: ' + ($_ | Out-String).Trim())
  # Before the app quit it is still running, so there is nothing to start again.
  if ($appQuit) { Start-HermesAgain }
  exit 1
} finally {
  Set-Location $env:TEMP
  if ($Swap) { Remove-OutsideTask (Get-SwapTaskName $Attempt) }
  Remove-Item -LiteralPath $ReadyFile -Force -ErrorAction SilentlyContinue
  if ([IO.Path]::GetFileName($PSScriptRoot).StartsWith('hermes-relaunch-')) {
    Remove-Item -LiteralPath $PSScriptRoot -Recurse -Force -ErrorAction SilentlyContinue
  }
}
