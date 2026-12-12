# Right before OLD's in-app update: stop OLD's background gateway only when OLD predates the
# package-update drain. The gateway `gateway ensure` starts outlives the app and runs from inside
# the package, so Windows refuses the swap (0x80073D02, "apps need to be closed") unless something
# stops it first. A release that ships hermes_cli/windows_package_update_gateways.py (#168133)
# pauses it itself, and the leg must exercise that drain, so it is left running. An older release
# (v1.0.0 to v1.0.2) cannot, and the update is performed by OLD's code, so the leg does what those
# users are told to do: `hermes gateway stop` with the OLD package's own CLI.
# The capability is read from OLD's installed tree, not from a version list.
param(
    [Parameter(Mandatory = $true)][string]$OldInstallLocation,
    # OLD's install-stamp.json (app/resources): tag and the payload's runtime layout.
    [Parameter(Mandatory = $true)]$Stamp,
    [Parameter(Mandatory = $true)][string]$ProofDir
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$payload = Join-Path $OldInstallLocation 'app/resources/agent-payload'
$drainModule = Join-Path (Join-Path $payload $Stamp.runtime.repoDir) 'hermes_cli/windows_package_update_gateways.py'
$report = [ordered]@{
    oldTag      = $Stamp.tag
    drainModule = $drainModule
    hasDrain    = [bool](Test-Path -LiteralPath $drainModule)
    stopped     = $false
    exitCode    = $null
}
New-Item -ItemType Directory -Force -Path $ProofDir | Out-Null
$reportPath = Join-Path $ProofDir 'old-gateway.json'
try {
    if ($report.hasDrain) {
        Write-Host "  [old gateway] OLD $($Stamp.tag) drains its gateway for a package update (#168133); leaving it running"
        return
    }
    Write-Host "::notice title=OLD gateway stopped before the update::OLD $($Stamp.tag) has no package-update gateway drain (#168133), so its background gateway would hold the package (0x80073D02). Running what its users are told: hermes gateway stop"
    & (Join-Path $payload $Stamp.runtime.commands.hermes) gateway stop
    $report.exitCode = $LASTEXITCODE
    if ($LASTEXITCODE -ne 0) { throw "OLD's hermes gateway stop exited $LASTEXITCODE" }
    $report.stopped = $true
} finally {
    ConvertTo-Json -InputObject $report | Set-Content -LiteralPath $reportPath -Encoding UTF8
}
