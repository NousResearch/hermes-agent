[CmdletBinding()]
param(
    [string]$Container = '',
    # Replace a customized runtime SOUL.md (a timestamped backup is kept next to it).
    [switch]$ForceSoul,
    # Initialize the kanban board and enable the kanban toolset on Telegram.
    [switch]$EnableKanban,
    [switch]$SkipSoul,
    [switch]$SkipCron
)

# Consolidates the TARS persona and routines into a running Windows Docker gateway
# without overwriting existing state:
#   - SOUL.md: installed when missing or still the stock Hermes default; a customized
#     file is left alone unless -ForceSoul (then backed up first).
#   - Cron jobs from docker/tars-cron-jobs.json: created paused, skipped when a job
#     with the same name already exists.
#   - Kanban (opt-in): idempotent init + toolset enable; review_dispatch comes from
#     the safe config snapshot (docker/hermes-runtime-config.json).

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not $Container) {
    $composeFile = Join-Path $repoRoot 'docker-compose.windows.yml'
    $Container = (& docker compose -f $composeFile ps -q gateway 2>$null | Select-Object -First 1)
    if (-not $Container) {
        throw "The gateway service from '$composeFile' is not running. Start it or pass -Container."
    }
    $Container = "$Container".Trim()
}

function Invoke-InContainer {
    param([Parameter(Mandatory)][string[]]$Arguments, [switch]$AllowFailure)

    $previousErrorAction = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        $output = & docker exec $Container @Arguments 2>&1
        $exitCode = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $previousErrorAction
    }
    if ($exitCode -ne 0 -and -not $AllowFailure) {
        throw "'$($Arguments -join ' ')' failed in container '$Container': $output"
    }
    return [pscustomobject]@{ ExitCode = $exitCode; Output = $output }
}

function Install-Soul {
    $source = Join-Path $repoRoot 'docker\SOUL.md'
    $target = '/opt/data/SOUL.md'
    $desired = (Get-Content -Raw -Encoding UTF8 $source).Trim()

    $current = Invoke-InContainer -Arguments @('cat', $target) -AllowFailure
    if ($current.ExitCode -eq 0) {
        $currentText = (($current.Output | ForEach-Object { "$_" }) -join "`n").Trim()
        if ($currentText -eq $desired) {
            Write-Host 'SOUL.md: already the TARS persona, nothing to do.'
            return
        }
        $isStockDefault = $currentText.StartsWith('You are Hermes Agent, built by Nous Research.') -and $currentText.Length -lt 1200
        if (-not $isStockDefault -and -not $ForceSoul) {
            Write-Warning 'SOUL.md: the runtime file is customized; leaving it untouched. Re-run with -ForceSoul to replace it (a backup is kept).'
            return
        }
        $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
        Invoke-InContainer -Arguments @('cp', '-p', $target, "$target.bak-$stamp") | Out-Null
        Write-Host "SOUL.md: previous file backed up to $target.bak-$stamp"
    }

    & docker cp $source "${Container}:$target"
    if ($LASTEXITCODE -ne 0) { throw 'docker cp of SOUL.md failed.' }
    Invoke-InContainer -Arguments @('chown', 'hermes:hermes', $target) -AllowFailure | Out-Null
    Write-Host 'SOUL.md: TARS persona installed. Send /new in open chats to load it.'
}

function Install-CronJobs {
    $definition = Get-Content -Raw -Encoding UTF8 (Join-Path $repoRoot 'docker\tars-cron-jobs.json') | ConvertFrom-Json

    $existingNames = @()
    $store = Invoke-InContainer -Arguments @('cat', '/opt/data/cron/jobs.json') -AllowFailure
    if ($store.ExitCode -eq 0) {
        $storeJson = (($store.Output | ForEach-Object { "$_" }) -join "`n") | ConvertFrom-Json
        if ($storeJson.PSObject.Properties['jobs']) {
            $existingNames = @($storeJson.jobs | ForEach-Object { $_.name })
        }
    }

    $homeChannel = Invoke-InContainer -Arguments @('sh', '-c', 'grep -Eq "^TELEGRAM_HOME_CHANNEL=.+" /opt/data/.env') -AllowFailure
    if ($homeChannel.ExitCode -ne 0) {
        Write-Warning 'TELEGRAM_HOME_CHANNEL is not set in .hermes-docker/.env; Telegram deliveries will be blocked by preflight until it is.'
    }

    foreach ($job in $definition.jobs) {
        if ($existingNames -contains $job.name) {
            Write-Host "cron: '$($job.name)' already exists, skipped."
            continue
        }
        $arguments = @('hermes', 'cron', 'create', $job.schedule, $job.prompt,
            '--name', $job.name,
            '--deliver', $job.deliver,
            '--timezone', $job.timezone,
            '--grace-minutes', "$($job.grace_minutes)",
            '--paused')
        foreach ($skill in @($job.skills)) {
            if ($skill) { $arguments += @('--skill', $skill) }
        }
        Invoke-InContainer -Arguments $arguments | Out-Null
        Write-Host "cron: '$($job.name)' created (paused)."
    }
    Write-Host 'cron: test with "hermes cron run <id>", then "hermes cron resume <id>". List ids with "hermes cron list --all".'
}

function Enable-Kanban {
    Invoke-InContainer -Arguments @('hermes', 'kanban', 'init') | Out-Null
    Invoke-InContainer -Arguments @('hermes', 'tools', 'enable', 'kanban', '--platform', 'telegram') | Out-Null
    $review = Invoke-InContainer -Arguments @('hermes', 'config', 'get', 'kanban.review_dispatch', '--json') -AllowFailure
    if ("$($review.Output)" -notmatch 'false') {
        Write-Warning 'kanban.review_dispatch is not false; run "just sync-docker-runtime-config Import" to apply the safe snapshot.'
    }
    Write-Host 'kanban: board ready and toolset enabled on Telegram. Restart the gateway and send /new in Telegram.'
}

if (-not $SkipSoul) { Install-Soul }
if (-not $SkipCron) { Install-CronJobs }
if ($EnableKanban) { Enable-Kanban }
