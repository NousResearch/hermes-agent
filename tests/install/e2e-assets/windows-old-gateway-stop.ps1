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
    # A healthy stop takes seconds; a stuck one fails here instead of using up the leg's clock
    # (unbounded, it once held a live leg until the job timed out).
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
}
New-Item -ItemType Directory -Force -Path $ProofDir | Out-Null
try {
    if ($report.hasDrain) {
        Write-Host "  [old gateway] OLD $($Stamp.tag) drains its gateway for a package update (#168133); leaving it running"
        return
    }
    $report.cli = Get-CliAlias
    Write-Host "::notice title=OLD gateway stopped before the update::OLD $($Stamp.tag) has no package-update gateway drain (#168133), so its background gateway would hold the package (0x80073D02). Running what its users are told: $(Split-Path -Leaf $report.cli) gateway stop"
    $stdout = Join-Path $ProofDir 'old-gateway-stop.out.log'
    $stderr = Join-Path $ProofDir 'old-gateway-stop.err.log'
    # If the CLI's Python hangs, it writes every thread's stack here (sitecustomize runs at startup).
    $stacks = Join-Path $ProofDir 'old-gateway-stop.stacks.txt'
    $site = Join-Path $ProofDir 'old-gateway-stop-site'
    New-Item -ItemType Directory -Force -Path $site | Out-Null
    Set-Content -LiteralPath (Join-Path $site 'sitecustomize.py') -Encoding ASCII -Value @(
        'import faulthandler',
        "faulthandler.dump_traceback_later($([Math]::Max(1, $StopTimeoutSeconds - 15)), file=open(r'$stacks', 'w'))"
    )
    # A job keeps the wait bounded whatever the CLI does; its input is empty, so a prompt reads
    # end-of-file instead of waiting on the runner's stdin.
    $job = Start-Job -ArgumentList $report.cli, $stdout, $stderr, $site -ScriptBlock {
        param($Cli, $Out, $Err, $Site)
        $env:PYTHONUNBUFFERED = '1'
        $env:PYTHONPATH = $Site
        $null | & $Cli gateway stop > $Out 2> $Err
        $LASTEXITCODE
    }
    try {
        $finished = [bool](Wait-Job $job -Timeout $StopTimeoutSeconds)
        if ($finished) { $report.exitCode = [int]@(Receive-Job $job)[-1] }
    } finally { Remove-Job $job -Force }
    foreach ($log in @($stdout, $stderr, $stacks)) {
        Get-Content -LiteralPath $log -ErrorAction SilentlyContinue | ForEach-Object { Write-Host "  [old gateway stop] $_" }
    }
    if (-not $finished) {
        $report.timedOut = $true
        $prefix = $OldInstallLocation.TrimEnd('\') + '\'
        Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase) } |
            ForEach-Object { Write-Host "  [old gateway] still running: $(Format-ProcessLine (Format-ProcessRecord $_))" }
        throw "OLD's gateway stop did not finish within ${StopTimeoutSeconds}s"
    }
    if ($report.exitCode -ne 0) { throw "OLD's gateway stop exited $($report.exitCode)" }
    $report.stopped = $true
} finally {
    ConvertTo-Json -InputObject $report | Set-Content -LiteralPath (Join-Path $ProofDir 'old-gateway.json') -Encoding UTF8
}
