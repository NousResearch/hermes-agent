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

  $familyName = [string]$current.PackageFamilyName
  $underscoreIdx = $familyName.LastIndexOf('_')
  if ($underscoreIdx -lt 0) {
    Write-JsonLine @{ event = 'error'; ok = $false; error = "Unexpected package family name: $familyName" }
    exit 2
  }
  $publisherId = $familyName.Substring($underscoreIdx + 1)
  $arch = ([string]$current.Architecture).ToLowerInvariant()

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

  Write-JsonLine @{
    event = 'progress'
    stage = 'fetch'
    percent = $null
    message = 'Downloading and staging the Hermes update.'
  }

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
  $task = $asTaskProg.MakeGenericMethod(
    [Windows.Management.Deployment.DeploymentResult],
    [Windows.Management.Deployment.DeploymentProgress]
  ).Invoke($null, @($op))
  $task.Wait(-1) | Out-Null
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
