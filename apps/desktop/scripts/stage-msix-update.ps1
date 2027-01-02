# Stage a Windows MSIX/MSIXBundle update while Hermes stays running.
# Emits line-delimited JSON status records to stdout so the caller can drive
# progress UI without stopping the bundled backend until the swap is ready.
# It only stages: the relaunch waiter later registers the installed family at the descriptor's
# version by full name, so a package of any other identity at the URI is never registered.
param(
  [Parameter(Mandatory = $true)][string]$PackageUri,
  [Parameter(Mandatory = $true)][string]$IdentityName,
  [Parameter(Mandatory = $true)][string]$Publisher,
  [Parameter(Mandatory = $true)][string]$TargetVersion
)

$ErrorActionPreference = 'Stop'

function Write-JsonLine([hashtable]$Payload) {
  [Console]::Out.WriteLine(($Payload | ConvertTo-Json -Compress))
  [Console]::Out.Flush()
}

# Windows checks a newly installed or updated package's files at its first launch (AppXDeploymentServer
# event 8100, closed by 8101, or by 8104 when it fails). Staging the next version of the family during
# that check makes it fail, and App Integrity then terminates the running app, this stager included
# (seen on Win11 22631). The check took 2 to 6 minutes on a test VM, so wait for it rather than guess a
# delay. Returns 'pending', 'clear', or 'unknown' when the log can't be read.
function Get-ValidationState([string]$FullName) {
  try {
    $events = @(Get-WinEvent -ErrorAction Stop -FilterHashtable @{
        LogName = 'Microsoft-Windows-AppXDeploymentServer/Operational'
        Id = 8100, 8101, 8104
        StartTime = (Get-Date).AddDays(-1)
      } | Where-Object { [string]$_.Message -like "*$FullName*" })
  } catch {
    return 'unknown'
  }
  # Record ids order a log's events; several can share a timestamp.
  $latest = $events | Sort-Object RecordId | Select-Object -Last 1
  if ($latest -and $latest.Id -eq 8100) {
    return 'pending'
  }
  return 'clear'
}

try {
  $current = Get-AppxPackage -Name $IdentityName | Select-Object -First 1
  if (-not $current) {
    Write-JsonLine @{ event = 'error'; ok = $false; error = "No installed package named $IdentityName" }
    exit 2
  }

  if ([string]$current.Publisher -cne $Publisher) {
    Write-JsonLine @{ event = 'error'; ok = $false; error = "Descriptor publisher $Publisher does not match the installed $($current.Publisher)" }
    exit 2
  }

  if ([string]$current.Version -eq $TargetVersion) {
    Write-JsonLine @{ event = 'done'; ok = $true; alreadyCurrent = $true; version = $TargetVersion }
    exit 0
  }

  # An unreadable log means no check is known to run, as before this wait existed. Once a check has
  # been seen, only its end clears it: a failed read mid-check is not the check finishing.
  $installedFullName = [string]$current.PackageFullName
  if ((Get-ValidationState $installedFullName) -eq 'pending') {
    Write-JsonLine @{ event = 'progress'; stage = 'fetch'; percent = $null; message = 'Waiting for Windows to finish checking this version of Hermes.' }
    $deadline = (Get-Date).AddMinutes(10)
    while ((Get-ValidationState $installedFullName) -ne 'clear') {
      if ((Get-Date) -gt $deadline) {
        Write-JsonLine @{ event = 'error'; ok = $false; error = 'Windows is still checking this version of Hermes. Try the update again in a few minutes.' }
        exit 1
      }
      Start-Sleep -Seconds 5
    }
  }

  $familyName = [string]$current.PackageFamilyName
  $underscoreIdx = $familyName.LastIndexOf('_')
  if ($underscoreIdx -lt 0) {
    Write-JsonLine @{ event = 'error'; ok = $false; error = "Unexpected package family name: $familyName" }
    exit 2
  }
  $publisherId = $familyName.Substring($underscoreIdx + 1)
  $arch = ([string]$current.Architecture).ToLowerInvariant()

  # phase 'staging' starts the caller's staging timeout afresh, so the wait above doesn't eat into it.
  Write-JsonLine @{
    event = 'progress'
    stage = 'fetch'
    phase = 'staging'
    percent = $null
    message = 'Downloading and staging the Hermes update.'
  }

  Add-Type -AssemblyName System.Runtime.WindowsRuntime
  $asTaskProg = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperationWithProgress`2'
  })[0]
  if (-not $asTaskProg) {
    Write-JsonLine @{ event = 'error'; ok = $false; error = 'WinRT IAsyncOperationWithProgress AsTask projection unavailable' }
    exit 1
  }

  $null = [Windows.Management.Deployment.PackageManager, Windows.Management.Deployment, ContentType = WindowsRuntime]
  $null = [Windows.Management.Deployment.StagePackageOptions, Windows.Management.Deployment, ContentType = WindowsRuntime]
  $null = [Windows.Management.Deployment.DeploymentResult, Windows.Management.Deployment, ContentType = WindowsRuntime]
  $null = [Windows.Management.Deployment.DeploymentProgress, Windows.Management.Deployment, ContentType = WindowsRuntime]

  $pm = New-Object Windows.Management.Deployment.PackageManager
  try {
    $options = New-Object Windows.Management.Deployment.StagePackageOptions
  } catch {
    Write-JsonLine @{ event = 'unsupported'; ok = $false; error = 'StagePackageOptions is unavailable on this Windows build' }
    exit 3
  }

  # Stage only: nothing in the package at this URI is registered here. Registering it (Add with
  # DeferRegistrationWhenPackagesAreInUse) would register a package of another family at once,
  # because nothing has it in use. The waiter registers only the full name built below.
  $uri = New-Object System.Uri($PackageUri)
  $op = $pm.StagePackageByUriAsync($uri, $options)
  $types = [Windows.Management.Deployment.DeploymentResult], [Windows.Management.Deployment.DeploymentProgress]
  $latest = $null
  $task = $null
  try {
    # Generic, so the in-box compiler needs no Windows metadata.
    Add-Type 'public class HermesLatest<T> : System.IProgress<T> { public T Value; public void Report(T value) { Value = value; } }'
    $asTaskReporting = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
      $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 2 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperationWithProgress`2' -and $_.GetParameters()[1].ParameterType.Name -eq 'IProgress`1'
    })[0]
    $latest = [Activator]::CreateInstance(('HermesLatest`1' -as [type]).MakeGenericType($types[1]))
    $task = $asTaskReporting.MakeGenericMethod($types).Invoke($null, @($op, $latest))
  } catch {
    # Without progress the update still installs, within the caller's one timeout.
    $latest = $null
    $task = $asTaskProg.MakeGenericMethod($types).Invoke($null, @($op))
  }

  # Each further percent is a 'staging' line, which starts the caller's timeout afresh: only a download
  # that stopped moving runs into it, not a slow one.
  $percent = 0
  while (-not $task.Wait(5000)) {
    if ($latest -and $latest.Value.percentage -gt $percent) {
      $percent = [int]$latest.Value.percentage
      Write-JsonLine @{ event = 'progress'; stage = 'fetch'; phase = 'staging'; percent = $percent; message = 'Downloading and staging the Hermes update.' }
    }
  }
  $result = $task.Result

  $hr = if ($result.ExtendedErrorCode) { $result.ExtendedErrorCode.HResult } else { 0 }
  if ($hr -ne 0) {
    $hrHex = '0x{0:X8}' -f ($hr -band 0xFFFFFFFF)
    $msg = if ($result.ErrorText) { [string]$result.ErrorText } elseif ($result.ExtendedErrorCode) { [string]$result.ExtendedErrorCode.Message } else { "Staging failed ($hrHex)" }
    Write-JsonLine @{ event = 'error'; ok = $false; hresult = $hrHex; error = $msg }
    exit 1
  }

  # The installed family and the descriptor's version, never what the URI served: a staged
  # package with any other identity is left unregistered, and the waiter's registration of this
  # name fails into its App Installer fallback. A staged, unregistered package is not listed for
  # the user, so the name is built rather than looked up.
  $stagedFullName = "${IdentityName}_${TargetVersion}_${arch}__${publisherId}"

  Write-JsonLine @{
    event = 'done'
    ok = $true
    stagedFullName = $stagedFullName
    version = $TargetVersion
  }
  exit 0
} catch {
  $ex = $_.Exception
  while ($ex.InnerException) { $ex = $ex.InnerException }
  $hrHex = '0x{0:X8}' -f ($ex.HResult -band 0xFFFFFFFF)
  Write-JsonLine @{ event = 'error'; ok = $false; hresult = $hrHex; error = [string]$ex.Message }
  exit 1
}
