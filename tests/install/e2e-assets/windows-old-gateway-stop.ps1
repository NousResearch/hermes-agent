# Right before OLD's in-app update: stop OLD's background gateway only when OLD predates the
# package-update drain. The gateway `gateway ensure` starts outlives the app and runs from inside
# the package, so Windows refuses the swap (0x80073D02, "apps need to be closed") unless something
# stops it first. A release that ships hermes_cli/windows_package_update_gateways.py (#168133)
# pauses it itself, and the leg must exercise that drain, so it is left running. An older release
# (v1.0.0 to v1.0.2) cannot, and the update is performed by OLD's code, so the leg does what those
# users are told to do: `gateway stop` through OLD's own CLI alias.
# The capability is read from OLD's installed tree, not from a version list.
param(
    [Parameter(Mandatory = $true)][string]$OldInstallLocation,
    # OLD's install-stamp.json (app/resources): tag and the payload's runtime layout.
    [Parameter(Mandatory = $true)]$Stamp,
    # OLD's AppxManifest (Get-AppxPackageManifest): names the CLI's app execution alias.
    [Parameter(Mandatory = $true)][xml]$Manifest,
    [Parameter(Mandatory = $true)][string]$ProofDir,
    [string]$AliasDir = (Join-Path $env:LOCALAPPDATA 'Microsoft\WindowsApps'),
    # A healthy stop takes seconds; a stuck one fails here instead of using up the leg's clock.
    [int]$StopTimeoutSeconds = 120
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
. (Join-Path $PSScriptRoot 'windows-process-records.ps1')

# The alias a user types. Only it starts the launcher inside the package: started by path from
# outside, the payload's Python is refused (Access is denied).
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

function Get-ProcessTree([int]$RootId) {
    $all = @(Get-CimInstance Win32_Process)
    $ids = @($RootId)
    $tree = @()
    for ($i = 0; $i -lt $ids.Count; $i++) {
        foreach ($child in @($all | Where-Object { $_.ParentProcessId -eq $ids[$i] })) {
            $ids += $child.ProcessId
            $tree += Format-ProcessRecord $child
        }
    }
    return $tree
}

$payload = Join-Path $OldInstallLocation 'app/resources/agent-payload'
$drainModule = Join-Path (Join-Path $payload $Stamp.runtime.repoDir) 'hermes_cli/windows_package_update_gateways.py'
$report = [ordered]@{
    oldTag      = $Stamp.tag
    drainModule = $drainModule
    hasDrain    = [bool](Test-Path -LiteralPath $drainModule)
    cli         = $null
    stopped     = $false
    exitCode    = $null
    timedOut    = $false
    stuck       = @()
}
New-Item -ItemType Directory -Force -Path $ProofDir | Out-Null
try {
    if ($report.hasDrain) {
        Write-Host "  [old gateway] OLD $($Stamp.tag) drains its gateway for a package update (#168133); leaving it running"
        return
    }
    $report.cli = Get-CliAlias
    Write-Host "::notice title=OLD gateway stopped before the update::OLD $($Stamp.tag) has no package-update gateway drain (#168133), so its background gateway would hold the package (0x80073D02). Running what its users are told: $(Split-Path -Leaf $report.cli) gateway stop"
    $stdin = Join-Path $ProofDir 'old-gateway-stop.stdin'
    $stdout = Join-Path $ProofDir 'old-gateway-stop.out.log'
    $stderr = Join-Path $ProofDir 'old-gateway-stop.err.log'
    Set-Content -LiteralPath $stdin -Value $null
    $saved = [Environment]::GetEnvironmentVariable('PYTHONUNBUFFERED')
    $env:PYTHONUNBUFFERED = '1'
    try {
        # No console input: a prompt reads end-of-file instead of waiting on the runner's stdin.
        $stop = Start-Process -FilePath $report.cli -ArgumentList @('gateway', 'stop') -PassThru -NoNewWindow `
            -RedirectStandardInput $stdin -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    } finally {
        [Environment]::SetEnvironmentVariable('PYTHONUNBUFFERED', $saved)
    }
    # Start-Process returns a process with no open handle; once it exits, ExitCode reads as $null.
    $null = $stop.Handle
    if (-not $stop.WaitForExit($StopTimeoutSeconds * 1000)) {
        $report.timedOut = $true
        $report.stuck = @(Get-ProcessTree $stop.Id)
        foreach ($record in $report.stuck) { Write-Host "  [old gateway] still running: $(Format-ProcessLine $record)" }
        & taskkill.exe /T /F /PID $stop.Id | Out-Null
    }
    foreach ($log in @($stdout, $stderr)) {
        Get-Content -LiteralPath $log -ErrorAction SilentlyContinue | ForEach-Object { Write-Host "  [old gateway stop] $_" }
    }
    if ($report.timedOut) { throw "OLD's gateway stop did not finish within ${StopTimeoutSeconds}s" }
    $report.exitCode = $stop.ExitCode
    if ($stop.ExitCode -ne 0) { throw "OLD's gateway stop exited $($stop.ExitCode)" }
    $report.stopped = $true
} finally {
    ConvertTo-Json -InputObject $report -Depth 4 | Set-Content -LiteralPath (Join-Path $ProofDir 'old-gateway.json') -Encoding UTF8
}
