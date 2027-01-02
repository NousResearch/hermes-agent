# temp-dir.ps1 -- pick a temp directory the hand-off can write to (dot-sourced by
# windows.ps1 after the marker claim, before the first Add-Type).
#
# Add-Type compiles through csc, which writes its sources to the process temp
# directory (TMP, then TEMP). A TEMP this run cannot write to (a managed image,
# a redirected profile, a restricted integrity level) fails every compile
# and the whole hand-off with it (#173062). The run then moves to the Hermes
# home's scratch directory, marked as Hermes-exported the way
# hermes_constants.apply_scratch_tmp_env marks it, and the update child inherits it.

$script:TempFailure = $null   # set when nothing is writable; windows.ps1 aborts with it

function Test-WritableDirectory([string]$Path) {
    $probe = Join-Path $Path ("hermes-write-probe-{0}.tmp" -f [guid]::NewGuid().ToString("N"))
    try { [IO.File]::WriteAllText($probe, ""); Remove-Item -LiteralPath $probe -Force -ErrorAction SilentlyContinue; return $true } catch { return $false }
}

function Use-WritableTempDirectory {
    $current = [IO.Path]::GetTempPath()
    if (Test-WritableDirectory $current) { return }
    $scratch = Join-Path $HermesHome "cache\scratch"
    New-Item -ItemType Directory -Path $scratch -Force -ErrorAction SilentlyContinue | Out-Null
    if (-not (Test-WritableDirectory $scratch)) {
        $script:TempFailure = "Update aborted: Hermes cannot write to the temp directory $current or to $scratch. Nothing was changed. Point the TEMP and TMP user environment variables at a writable directory and try again."
        return
    }
    $env:TMP = $scratch
    $env:TEMP = $scratch
    $env:HERMES_SCRATCH_DIR = $scratch
    $script:TempDir = $scratch
    Write-HandoffLog "temp directory $current is not writable; this update uses $scratch"
}
