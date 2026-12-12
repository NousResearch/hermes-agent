# OLD releases without the package-update drain (v1.0.0 to v1.0.2) quit for an in-app update
# while the gateway `gateway ensure` started keeps running from inside the package, so the
# relaunch waiter's re-registration fails with 0x80073D02 ("apps need to be closed"). #168133
# pauses that gateway before the app quits, but the swap is performed by OLD's code, so NEW
# cannot fix it for those users. The capability is read from OLD's installed tree, not a list.
#
#   -Mode Check  records whether OLD has the drain (proof/old-gateway.json) and returns it. An
#                OLD with the drain keeps its gateway, so the leg exercises the real drain.
#   -Mode Stop   runs once OLD's app has quit for the update, as the user advice says: "If the
#                update fails, run `hermes gateway stop`, then click Install in the App Installer
#                window." Stopping earlier does not hold: the open app starts a new gateway
#                within a second. It runs OLD's own CLI through its app execution alias (a path
#                launch from outside the package is refused or hangs). With NEW in the feed App
#                Installer can hold that launch behind its update prompt, so a CLI that has not
#                finished in -CliTimeoutSeconds is given up and the gateway python.exe running
#                from OLD's package is stopped by PID and creation time instead, logged as a kill.
param(
    [Parameter(Mandatory = $true)][ValidateSet('Check', 'Stop')][string]$Mode,
    [Parameter(Mandatory = $true)][string]$OldInstallLocation,
    # OLD's install-stamp.json (app/resources): tag and the payload's runtime layout.
    [Parameter(Mandatory = $true)]$Stamp,
    [Parameter(Mandatory = $true)][string]$ProofDir,
    # Stop only: OLD's AppxManifest, read before the swap (it names the CLI's alias).
    [xml]$Manifest,
    [string]$AliasDir = (Join-Path $env:LOCALAPPDATA 'Microsoft\WindowsApps'),
    [int]$CliTimeoutSeconds = 60,
    [int]$GoneTimeoutSeconds = 15
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
. (Join-Path $PSScriptRoot 'windows-process-records.ps1')

$payload = Join-Path $OldInstallLocation 'app/resources/agent-payload'
$drainModule = Join-Path (Join-Path $payload $Stamp.runtime.repoDir) 'hermes_cli/windows_package_update_gateways.py'
$prefix = $OldInstallLocation.TrimEnd('\', '/') + [IO.Path]::DirectorySeparatorChar
New-Item -ItemType Directory -Force -Path $ProofDir | Out-Null
$checkPath = Join-Path $ProofDir 'old-gateway.json'

if ($Mode -eq 'Check') {
    $hasDrain = [bool](Test-Path -LiteralPath $drainModule)
    ConvertTo-Json -InputObject ([ordered]@{ oldTag = $Stamp.tag; drainModule = $drainModule; hasDrain = $hasDrain }) |
        Set-Content -LiteralPath $checkPath -Encoding UTF8
    if ($hasDrain) { Write-Host "  [old gateway] OLD $($Stamp.tag) drains its gateway for a package update (#168133); leaving it running" }
    else { Write-Host "  [old gateway] OLD $($Stamp.tag) has no package-update gateway drain (#168133); its gateway is stopped once the app has quit for the update" }
    return $hasDrain
}

# The gateway: python.exe whose image is inside OLD's package (the app has quit by now).
function Get-OldGateways {
    @(Get-CimInstance Win32_Process | Where-Object {
        $_.Name -ieq 'python.exe' -and $_.ExecutablePath -and $_.ExecutablePath.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)
    } | ForEach-Object { Format-ProcessRecord $_ })
}

# The alias a user types for the manifest's `hermes` launcher.
function Get-CliAlias {
    $launcher = ('app/resources/agent-payload/' + $Stamp.runtime.commands.hermes) -replace '/', '\'
    foreach ($extension in @($Manifest.SelectNodes("//*[local-name()='Extension'][@Category='windows.appExecutionAlias']"))) {
        if ($extension.GetAttribute('Executable') -ieq $launcher) {
            $alias = @($extension.SelectNodes(".//*[local-name()='ExecutionAlias']"))[0]
            return Join-Path $AliasDir $alias.GetAttribute('Alias')
        }
    }
    throw "OLD's manifest has no app execution alias for $launcher"
}

$report = [ordered]@{
    oldTag      = $Stamp.tag
    gateways    = @(Get-OldGateways)
    cli         = $null
    cliExitCode = $null
    cliTimedOut = $false
    killed      = @()
    path        = 'none'
}
try {
    if ($report.gateways.Count -eq 0) {
        Write-Host '  [old gateway] no gateway is running from OLD''s package; nothing to stop'
        return $report.path
    }
    foreach ($record in $report.gateways) { Write-Host "  [old gateway] running from OLD's package: $(Format-ProcessLine $record)" }
    $report.cli = Get-CliAlias
    Write-Host "::notice title=OLD gateway stopped after the app quit::OLD $($Stamp.tag) has no package-update gateway drain (#168133), so its gateway holds the package (0x80073D02). Running what its users are told: $(Split-Path -Leaf $report.cli) gateway stop"
    $stdout = Join-Path $ProofDir 'old-gateway-stop.out.log'
    $stderr = Join-Path $ProofDir 'old-gateway-stop.err.log'
    # A job keeps the wait bounded whatever the launch does; its empty input means a prompt reads
    # end-of-file instead of waiting on the runner's stdin.
    $job = Start-Job -ArgumentList $report.cli, $stdout, $stderr -ScriptBlock {
        param($Cli, $Out, $Err)
        $env:PYTHONUNBUFFERED = '1'
        $null | & $Cli gateway stop > $Out 2> $Err
        $LASTEXITCODE
    }
    try {
        $finished = [bool](Wait-Job $job -Timeout $CliTimeoutSeconds)
        if ($finished) { $report.cliExitCode = [int]@(Receive-Job $job)[-1] }
    } finally { Remove-Job $job -Force }
    foreach ($log in @($stdout, $stderr)) {
        Get-Content -LiteralPath $log -ErrorAction SilentlyContinue | ForEach-Object { Write-Host "  [old gateway stop] $_" }
    }
    $report.cliTimedOut = -not $finished
    if ($finished -and $report.cliExitCode -eq 0) {
        $report.path = 'cli'
    } else {
        $why = if ($finished) { "exited $($report.cliExitCode)" } else { "did not finish within ${CliTimeoutSeconds}s" }
        Write-Host "::warning title=OLD gateway killed::OLD's CLI gateway stop $why; stopping OLD's gateway by PID and creation time instead"
        foreach ($record in $report.gateways) {
            # Only the process first seen: a reused PID has another creation time.
            $live = @(Get-OldGateways | Where-Object { $_.ProcessId -eq $record.ProcessId -and $_.CreationDate -eq $record.CreationDate })
            if ($live.Count -eq 0) { continue }
            Stop-Process -Id $record.ProcessId -Force
            Write-Host "  [old gateway] killed: $(Format-ProcessLine $record)"
            $report.killed += $record
        }
        $report.path = 'kill'
    }
    $deadline = (Get-Date).AddSeconds($GoneTimeoutSeconds)
    while (@(Get-OldGateways).Count -gt 0 -and (Get-Date) -lt $deadline) { Start-Sleep -Milliseconds 500 }
    $left = @(Get-OldGateways)
    if ($left.Count -gt 0) { throw "OLD's gateway still runs after the $($report.path) stop: $(@($left | ForEach-Object { Format-ProcessLine $_ }) -join '; ')" }
    Write-Host "  [old gateway] stopped (path: $($report.path))"
    return $report.path
} finally {
    ConvertTo-Json -InputObject $report -Depth 4 | Set-Content -LiteralPath (Join-Path $ProofDir 'old-gateway-stop.json') -Encoding UTF8
}
