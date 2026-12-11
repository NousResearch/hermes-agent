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
  [int]$PackageExitGraceSeconds = 10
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

function Register-StagedPackage([string]$FullName) {
  Add-Type -AssemblyName System.Runtime.WindowsRuntime
  $asTaskProg = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperationWithProgress`2'
  })[0]
  if (-not $asTaskProg) { throw 'WinRT IAsyncOperationWithProgress AsTask projection unavailable' }

  $null = [Windows.Management.Deployment.PackageManager, Windows.Management.Deployment, ContentType = WindowsRuntime]
  $null = [Windows.Management.Deployment.DeploymentOptions, Windows.Management.Deployment, ContentType = WindowsRuntime]
  $null = [Windows.Management.Deployment.DeploymentResult, Windows.Management.Deployment, ContentType = WindowsRuntime]
  $null = [Windows.Management.Deployment.DeploymentProgress, Windows.Management.Deployment, ContentType = WindowsRuntime]
  $pm = New-Object Windows.Management.Deployment.PackageManager

  # Electron helper children can exit briefly after the main PID disappears;
  # retry ERROR_PACKAGES_IN_USE (0x80073D02) before giving up.
  for ($regTry = 1; $regTry -le 5; $regTry++) {
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $hr = 0
    $errText = ''
    try {
      $op = $pm.RegisterPackageByFullNameAsync($FullName, $null, [Windows.Management.Deployment.DeploymentOptions]::None)
      $task = $asTaskProg.MakeGenericMethod(
        [Windows.Management.Deployment.DeploymentResult],
        [Windows.Management.Deployment.DeploymentProgress]
      ).Invoke($null, @($op))
      $task.Wait(-1) | Out-Null
      $res = $task.Result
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
    Write-WaiterLog "register attempt=$regTry fullName=$FullName hr=$hrHex sec=$([math]::Round($sw.Elapsed.TotalSeconds, 2)) err=$errText"
    if ($hr -eq 0) { return $true }
    if ($hrHex -ne '0x80073D02' -or $regTry -eq 5) { return $false }
    Start-Sleep -Seconds 1
  }
  return $false
}

# Windows replaces a package only once nothing runs from it: registering the new version fails with
# ERROR_PACKAGES_IN_USE (0x80073D02, "apps need to be closed") and App Installer cannot finish either.
# Hermes has quit by now, but the local gateway it started runs from the payload inside this package
# and outlives the app by design, and its children (shells, MCP servers) carry the package's identity
# too. Electron helpers get a grace period to exit on their own; whatever still runs from the old
# package then is stopped with its descendants. The new version's first launch starts the gateway again.
function Stop-PackageProcesses([string]$InstallLocation) {
  if (-not $InstallLocation) { return }
  $prefix = $InstallLocation.TrimEnd('\') + '\'
  $graceEnd = (Get-Date).AddSeconds($PackageExitGraceSeconds)
  while ($true) {
    $all = @(Get-CimInstance -ClassName Win32_Process)
    $roots = @($all | Where-Object { $_.ProcessId -ne $PID -and $_.ExecutablePath -and ([string]$_.ExecutablePath).StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase) })
    if (-not $roots.Count -or (Get-Date) -ge $graceEnd) { break }
    Start-Sleep -Milliseconds $PollMillis
  }
  if (-not $roots.Count) { return }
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
    Write-WaiterLog "stopping pid=$($process.ProcessId) $($process.Name): it still runs from the package being replaced ($($process.ExecutablePath))"
    Stop-Process -Id $process.ProcessId -Force -ErrorAction SilentlyContinue
  }
}

try {
  $ErrorActionPreference = 'Stop'
  Write-WaiterLog "start: parent=$ProcessId identity=$IdentityName timeout=${TimeoutSeconds}s staged=$StagedPackageFullName"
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
    # Compare absolute birth times. Process age changes on every poll.
    $birthMs = ([DateTimeOffset]$parent.StartTime).ToUnixTimeMilliseconds()
    if ([Math]::Abs($birthMs - $ProcessStartTimeMs) -gt 3000) { break }
    if ((Get-Date) -gt $deadline) { Write-WaiterLog 'timed out waiting for the parent to exit'; exit 3 }
    Start-Sleep -Milliseconds $PollMillis
  }

  # Best effort: a failed process query must not cost the swap its own attempt.
  try { Stop-PackageProcesses $installLocation }
  catch { Write-WaiterLog ('could not stop processes left in the old package: ' + ($_ | Out-String).Trim()) }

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
  Write-WaiterLog "timed out waiting for the package version to change from $fromVersion"
  exit 4
} catch {
  Write-WaiterLog ('failed: ' + ($_ | Out-String).Trim())
  exit 1
} finally {
  Set-Location $env:TEMP
  Remove-Item -LiteralPath $ReadyFile -Force -ErrorAction SilentlyContinue
  if ([IO.Path]::GetFileName($PSScriptRoot).StartsWith('hermes-relaunch-')) {
    Remove-Item -LiteralPath $PSScriptRoot -Recurse -Force -ErrorAction SilentlyContinue
  }
}
