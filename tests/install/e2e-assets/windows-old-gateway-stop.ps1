# Right before OLD's in-app update: stop OLD's background gateway only when OLD predates the
# package-update drain. The gateway `gateway ensure` starts outlives the app and runs from inside
# the package, so Windows refuses the swap (0x80073D02, "apps need to be closed") unless something
# stops it first. A release that ships hermes_cli/windows_package_update_gateways.py (#168133)
# pauses it itself, and the leg must exercise that drain, so it is left running. An older release
# (v1.0.0 to v1.0.2) cannot, and the update is performed by OLD's code, so the leg does what those
# users are told to do: `hermes gateway stop`, run by OLD's own CLI code on OLD's own Python.
# The capability is read from OLD's installed tree, not from a version list.
param(
    [Parameter(Mandatory = $true)][string]$OldInstallLocation,
    # OLD's install-stamp.json (app/resources): tag and the payload's runtime layout.
    [Parameter(Mandatory = $true)]$Stamp,
    [Parameter(Mandatory = $true)][string]$ProofDir,
    # A healthy stop takes seconds. A stuck one prints every thread's stack and fails here instead
    # of using up the leg's clock (an unbounded stop once held a live leg until its timeout).
    [int]$StopTimeoutSeconds = 120
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$payload = Join-Path $OldInstallLocation 'app/resources/agent-payload'
$repo = Join-Path $payload $Stamp.runtime.repoDir
$drainModule = Join-Path $repo 'hermes_cli/windows_package_update_gateways.py'
$report = [ordered]@{
    oldTag      = $Stamp.tag
    drainModule = $drainModule
    hasDrain    = [bool](Test-Path -LiteralPath $drainModule)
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
    Write-Host "::notice title=OLD gateway stopped before the update::OLD $($Stamp.tag) has no package-update gateway drain (#168133), so its background gateway would hold the package (0x80073D02). Running what its users are told: hermes gateway stop"
    # The payload's hermes launcher runs hermes_cli.main:main on this Python with this sys.path
    # (scripts/build/launcher_wrapper.py); running it here adds the stack dump on a hang.
    $entry = Join-Path $ProofDir 'old-gateway-stop.py'
    Set-Content -LiteralPath $entry -Encoding ASCII -Value @(
        'import faulthandler, sys',
        'faulthandler.dump_traceback_later(int(sys.argv[1]), exit=True)',
        "sys.argv = ['hermes', 'gateway', 'stop']",
        'from hermes_cli.main import main',
        'sys.exit(main())'
    )
    $stdin = Join-Path $ProofDir 'old-gateway-stop.stdin'
    $stdout = Join-Path $ProofDir 'old-gateway-stop.out.log'
    $stderr = Join-Path $ProofDir 'old-gateway-stop.err.log'
    Set-Content -LiteralPath $stdin -Value $null
    $childEnv = @{
        PYTHONPATH              = $repo + [IO.Path]::PathSeparator + (Join-Path $payload $Stamp.runtime.sitePackages)
        PYTHONUNBUFFERED        = '1'
        PYTHONDONTWRITEBYTECODE = '1'
    }
    $saved = @{}
    foreach ($name in $childEnv.Keys) {
        $saved[$name] = [Environment]::GetEnvironmentVariable($name)
        [Environment]::SetEnvironmentVariable($name, $childEnv[$name])
    }
    try {
        # No console input: a prompt reads end-of-file instead of waiting on the runner's stdin.
        $stop = Start-Process -FilePath (Join-Path $payload $Stamp.runtime.storePython) `
            -ArgumentList @(('"' + $entry + '"'), "$StopTimeoutSeconds") -PassThru -NoNewWindow `
            -RedirectStandardInput $stdin -RedirectStandardOutput $stdout -RedirectStandardError $stderr
        # Start-Process returns a process with no open handle; once it exits, ExitCode reads as $null.
        $null = $stop.Handle
        if (-not $stop.WaitForExit(($StopTimeoutSeconds + 30) * 1000)) {
            Stop-Process -Id $stop.Id -Force
            $stop.WaitForExit()
        }
    } finally {
        foreach ($name in $saved.Keys) { [Environment]::SetEnvironmentVariable($name, $saved[$name]) }
    }
    foreach ($log in @($stdout, $stderr)) {
        Get-Content -LiteralPath $log -ErrorAction SilentlyContinue | ForEach-Object { Write-Host "  [old gateway stop] $_" }
    }
    $report.exitCode = $stop.ExitCode
    $report.timedOut = [bool](Select-String -LiteralPath $stderr -SimpleMatch 'Timeout (' -Quiet)
    if ($report.timedOut) { throw "OLD's hermes gateway stop did not finish within ${StopTimeoutSeconds}s (stacks above)" }
    if ($stop.ExitCode -ne 0) { throw "OLD's hermes gateway stop exited $($stop.ExitCode)" }
    $report.stopped = $true
} finally {
    ConvertTo-Json -InputObject $report | Set-Content -LiteralPath (Join-Path $ProofDir 'old-gateway.json') -Encoding UTF8
}
