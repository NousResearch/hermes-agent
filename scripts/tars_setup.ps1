[CmdletBinding()]
param(
    [string]$Container = '',
    # Values used only to fill the USER.md seed in the runtime; never written to the repository.
    [string]$OperatorName = '',
    [string]$City = '',
    [string]$TimeZone = 'America/Sao_Paulo',
    # Replace a customized runtime SOUL.md (a timestamped backup is kept next to it).
    [switch]$ForceSoul,
    # Initialize the kanban board and enable the kanban toolset on Telegram.
    [switch]$EnableKanban,
    [switch]$SkipSoul,
    [switch]$SkipMemory,
    [switch]$SkipWorkspace,
    [switch]$SkipSkills,
    [switch]$SkipConfig,
    [switch]$SkipCron
)

# Consolidates the TARS persona, manual, skills and routines into the running Windows
# Docker gateway. It never overwrites a file that differs from the shipped one:
#   - SOUL.md: installed when missing or still the stock Hermes default. A customized
#     file is kept; the TARS version is written beside it as SOUL.tars.md (or replaces
#     it with -ForceSoul, after a timestamped backup).
#   - memories/USER.md and MEMORY.md: seed entries are appended only when no entry with
#     the same label exists and the file stays inside its character limit.
#   - workspace/AGENTS.md, workspace/tars/*.md and skills/tars/*: copied when missing;
#     an unedited older shipped version (found in git history) is updated in place after a
#     timestamped backup; an edited file gets the new version beside it as *.new.md.
#   - workspace/scripts, docs, coding: created when missing (persistent work folders).
#   - personalities.*, terminal.cwd, timezone: set only when unset or still the default.
#   - Cron jobs from docker/tars-cron-jobs.json: created paused, skipped by name.
#   - Kanban (opt-in): idempotent init + toolset enable.
# The script is ASCII on purpose (Windows PowerShell 5.1 reads BOM-less files as ANSI);
# every non-ASCII text comes from UTF-8 files under docker/.

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$utf8 = New-Object System.Text.UTF8Encoding($false)
[Console]::OutputEncoding = $utf8
$OutputEncoding = $utf8

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$tarsRoot = Join-Path $repoRoot 'docker\tars'
$dataRoot = '/opt/data'
$newFiles = New-Object System.Collections.Generic.List[string]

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
    return [pscustomobject]@{ ExitCode = $exitCode; Text = (($output | ForEach-Object { "$_" }) -join "`n") }
}

function Read-ContainerFile {
    # Returns $null when the file does not exist.
    param([Parameter(Mandatory)][string]$Path)
    $result = Invoke-InContainer -Arguments @('cat', $Path) -AllowFailure
    if ($result.ExitCode -ne 0) { return $null }
    return $result.Text
}

function Write-ContainerFile {
    param([Parameter(Mandatory)][string]$Path, [Parameter(Mandatory)][string]$Content)
    $parent = $Path.Substring(0, $Path.LastIndexOf('/'))
    Invoke-InContainer -Arguments @('mkdir', '-p', $parent) | Out-Null
    $temp = [System.IO.Path]::GetTempFileName()
    try {
        [System.IO.File]::WriteAllText($temp, $Content, $utf8)
        & docker cp $temp "${Container}:$Path"
        if ($LASTEXITCODE -ne 0) { throw "docker cp to $Path failed." }
    }
    finally {
        Remove-Item -Force $temp -ErrorAction SilentlyContinue
    }
    # Hand the file and any directories under /opt/data that lead to it to the hermes user,
    # one path at a time (never recursive: other services keep their own files here).
    $owned = @($Path)
    $dir = $parent
    while ($dir.Length -gt $dataRoot.Length -and $dir.StartsWith("$dataRoot/")) {
        $owned += $dir
        $dir = $dir.Substring(0, $dir.LastIndexOf('/'))
    }
    Invoke-InContainer -Arguments (@('chown', 'hermes:hermes') + $owned) -AllowFailure | Out-Null
}

function Read-RepoFile {
    param([Parameter(Mandatory)][string]$Path)
    return [System.IO.File]::ReadAllText($Path, $utf8)
}

function Normalize-Text {
    param([string]$Text)
    if ($null -eq $Text) { return $null }
    return ($Text -replace "`r`n", "`n").Trim()
}

function Test-ShippedVersion {
    # True when Text equals a version of Source committed earlier in this repository, i.e. a
    # file this script installed and the operator never edited. Needs git; without it, False.
    param([Parameter(Mandatory)][string]$Source, [Parameter(Mandatory)][AllowEmptyString()][string]$Text)
    $relative = $Source.Substring($repoRoot.Length).TrimStart('\', '/') -replace '\\', '/'
    $wanted = Normalize-Text $Text
    $previousErrorAction = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        $commits = @(& git -C $repoRoot log --format=%H -- $relative 2>$null)
        if ($LASTEXITCODE -ne 0) { return $false }
        foreach ($commit in $commits) {
            $old = (& git -C $repoRoot show "${commit}:$relative" 2>$null) -join "`n"
            if ($LASTEXITCODE -eq 0 -and (Normalize-Text $old) -ceq $wanted) { return $true }
        }
    }
    catch {
        return $false
    }
    finally {
        $ErrorActionPreference = $previousErrorAction
    }
    return $false
}

function Install-ManagedFile {
    # Copy when missing, skip when identical, otherwise write <name>.new<ext> beside it.
    param([Parameter(Mandatory)][string]$Source, [Parameter(Mandatory)][string]$Target)
    $desired = Read-RepoFile $Source
    $current = Read-ContainerFile $Target
    if ($null -eq $current) {
        Write-ContainerFile -Path $Target -Content $desired
        Write-Host "  + $Target"
        return
    }
    if ((Normalize-Text $current) -eq (Normalize-Text $desired)) {
        return
    }
    if (Test-ShippedVersion -Source $Source -Text $current) {
        # The runtime copy is an older shipped version nobody edited: update it in place,
        # keeping a timestamped backup next to it.
        $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
        Invoke-InContainer -Arguments @('cp', '-p', $Target, "$Target.bak-$stamp") | Out-Null
        Write-ContainerFile -Path $Target -Content $desired
        Write-Host "  ~ $Target (updated; backup $Target.bak-$stamp)"
        return
    }
    $dot = $Target.LastIndexOf('.')
    $alternate = if ($dot -gt $Target.LastIndexOf('/')) { $Target.Substring(0, $dot) + '.new' + $Target.Substring($dot) } else { "$Target.new" }
    Write-ContainerFile -Path $alternate -Content $desired
    $newFiles.Add("$Target -> $alternate")
}

function Install-Soul {
    $source = Join-Path $repoRoot 'docker\SOUL.md'
    $target = "$dataRoot/SOUL.md"
    $desired = Read-RepoFile $source
    $current = Read-ContainerFile $target

    if ($null -ne $current) {
        $currentText = Normalize-Text $current
        if ($currentText -eq (Normalize-Text $desired)) {
            Write-Host 'SOUL.md: already the TARS persona.'
            return
        }
        $isStockDefault = $currentText.StartsWith('You are Hermes Agent, built by Nous Research.') -and $currentText.Length -lt 1200
        if (-not $isStockDefault -and -not $ForceSoul) {
            Write-ContainerFile -Path "$dataRoot/SOUL.tars.md" -Content $desired
            Write-Warning "SOUL.md: the runtime file is customized; kept it and wrote the TARS version to $dataRoot/SOUL.tars.md. Re-run with -ForceSoul to replace it (a backup is kept)."
            return
        }
        $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
        Invoke-InContainer -Arguments @('cp', '-p', $target, "$target.bak-$stamp") | Out-Null
        Write-Host "SOUL.md: previous file backed up to $target.bak-$stamp"
    }
    Write-ContainerFile -Path $target -Content $desired
    Write-Host 'SOUL.md: TARS persona installed. Send /new in open chats to load it.'
}

function Get-EntryLabel {
    param([string]$Entry)
    $colon = $Entry.IndexOf(':')
    if ($colon -gt 0) { return $Entry.Substring(0, $colon).Trim().ToLowerInvariant() }
    return $Entry.Trim().ToLowerInvariant()
}

function Install-MemorySeed {
    param([Parameter(Mandatory)][string]$FileName, [Parameter(Mandatory)][int]$Limit, [hashtable]$Values = @{})
    $delimiter = "`n" + [char]0x00A7 + "`n"
    $seedText = Normalize-Text (Read-RepoFile (Join-Path $tarsRoot "memories\$FileName"))
    foreach ($key in $Values.Keys) { $seedText = $seedText.Replace("{{$key}}", $Values[$key]) }
    $seedEntries = @($seedText -split [regex]::Escape($delimiter) | ForEach-Object { $_.Trim() } | Where-Object { $_ })

    $target = "$dataRoot/memories/$FileName"
    $currentText = Normalize-Text (Read-ContainerFile $target)
    $entries = New-Object System.Collections.Generic.List[string]
    if ($currentText) {
        foreach ($entry in ($currentText -split [regex]::Escape($delimiter))) {
            if ($entry.Trim()) { $entries.Add($entry.Trim()) }
        }
    }
    $labels = @($entries | ForEach-Object { Get-EntryLabel $_ })

    $added = 0
    foreach ($entry in $seedEntries) {
        if ($labels -contains (Get-EntryLabel $entry)) { continue }
        $candidate = (@($entries) + @($entry)) -join $delimiter
        if ($candidate.Length -gt $Limit) {
            Write-Warning "$FileName`: no room for '$((Get-EntryLabel $entry))' within $Limit chars; skipped."
            continue
        }
        $entries.Add($entry)
        $added++
    }
    if ($added -gt 0) {
        Write-ContainerFile -Path $target -Content ($entries -join $delimiter)
        Write-Host "$FileName`: added $added seed entr$(if ($added -eq 1) { 'y' } else { 'ies' })."
    }
    else {
        Write-Host "$FileName`: nothing to add."
    }
}

function Get-ConfigInt {
    param([string]$Key, [int]$Default)
    $result = Invoke-InContainer -Arguments @('hermes', 'config', 'get', $Key, '--json') -AllowFailure
    $value = 0
    if ($result.ExitCode -eq 0 -and [int]::TryParse(($result.Text.Trim() -split "`n")[-1].Trim(), [ref]$value)) { return $value }
    return $Default
}

function Install-Memories {
    $name = $OperatorName
    if (-not $name) {
        $gitName = (& git -C $repoRoot config user.name 2>$null)
        if ($gitName) { $name = ("$gitName".Trim() -split '\s+')[0] }
    }
    if (-not $name) { $name = $env:USERNAME }
    $cityValue = if ($City) { $City } else { 'S' + [char]0x00E3 + 'o Paulo' }
    Install-MemorySeed -FileName 'USER.md' -Limit (Get-ConfigInt 'memory.user_char_limit' 1375) `
        -Values @{ NOME = $name; CIDADE = $cityValue; FUSO = $TimeZone }
    Install-MemorySeed -FileName 'MEMORY.md' -Limit (Get-ConfigInt 'memory.memory_char_limit' 2200)
}

function Install-Workspace {
    $workspace = Join-Path $tarsRoot 'workspace'
    Write-Host 'workspace:'
    Install-ManagedFile -Source (Join-Path $workspace 'AGENTS.md') -Target "$dataRoot/workspace/AGENTS.md"
    Get-ChildItem -File (Join-Path $workspace 'tars') | Sort-Object Name | ForEach-Object {
        Install-ManagedFile -Source $_.FullName -Target "$dataRoot/workspace/tars/$($_.Name)"
    }
    Install-ManagedFile -Source (Join-Path $tarsRoot 'PERSONALITY.yaml') -Target "$dataRoot/workspace/tars/PERSONALITY.yaml"
    # Persistent folders for what TARS creates (see "Onde salvar arquivos" in AGENTS.md).
    # mkdir -p keeps existing folders and their files untouched.
    $folders = @('scripts', 'docs', 'coding') | ForEach-Object { "$dataRoot/workspace/$_" }
    Invoke-InContainer -Arguments (@('mkdir', '-p') + $folders) | Out-Null
    Invoke-InContainer -Arguments (@('chown', 'hermes:hermes') + $folders) -AllowFailure | Out-Null
    Write-Host "  folders: $($folders -join ', ')"
}

function Install-Skills {
    Write-Host 'skills:'
    Get-ChildItem -Directory (Join-Path $tarsRoot 'skills') | Sort-Object Name | ForEach-Object {
        Install-ManagedFile -Source (Join-Path $_.FullName 'SKILL.md') -Target "$dataRoot/skills/tars/$($_.Name)/SKILL.md"
    }
}

function Set-ConfigIfDefault {
    param([string]$Key, [string]$Value, [string[]]$DefaultValues)
    $result = Invoke-InContainer -Arguments @('hermes', 'config', 'get', $Key, '--json') -AllowFailure
    $current = if ($result.ExitCode -eq 0) { (($result.Text.Trim() -split "`n")[-1]).Trim().Trim('"') } else { '' }
    if ($current -eq $Value) { return }
    if ($DefaultValues -notcontains $current) {
        Write-Warning "config: $Key is '$current'; kept it (TARS expects '$Value')."
        return
    }
    Invoke-InContainer -Arguments @('hermes', 'config', 'set', $Key, $Value) | Out-Null
    Write-Host "config: $Key = $Value"
}

function Install-Config {
    Set-ConfigIfDefault -Key 'terminal.cwd' -Value "$dataRoot/workspace" -DefaultValues @('', '.')
    Set-ConfigIfDefault -Key 'timezone' -Value $TimeZone -DefaultValues @('')

    $yamlPath = "$dataRoot/workspace/tars/PERSONALITY.yaml"
    $parsed = Invoke-InContainer -Arguments @('/opt/hermes/.venv/bin/python', '-I', '-c',
        'import json,sys,yaml; print(json.dumps(yaml.safe_load(open(sys.argv[1], encoding=''utf-8''))))', $yamlPath) -AllowFailure
    if ($parsed.ExitCode -ne 0) {
        Write-Warning "personalities: could not read $yamlPath; skipped."
        return
    }
    $modes = ($parsed.Text.Trim() -split "`n")[-1] | ConvertFrom-Json
    foreach ($mode in $modes.PSObject.Properties) {
        $existing = Invoke-InContainer -Arguments @('hermes', 'config', 'get', "personalities.$($mode.Name)", '--json') -AllowFailure
        if ($existing.ExitCode -eq 0) {
            Write-Host "personalities: '$($mode.Name)' already set, kept."
            continue
        }
        Invoke-InContainer -Arguments @('hermes', 'config', 'set', "personalities.$($mode.Name).description", $mode.Value.description) | Out-Null
        Invoke-InContainer -Arguments @('hermes', 'config', 'set', "personalities.$($mode.Name).system_prompt", $mode.Value.system_prompt) | Out-Null
        Write-Host "personalities: '$($mode.Name)' added."
    }
}

function Install-CronJobs {
    $definition = Read-RepoFile (Join-Path $repoRoot 'docker\tars-cron-jobs.json') | ConvertFrom-Json

    $existing = @{}
    $storeText = Read-ContainerFile "$dataRoot/cron/jobs.json"
    if ($storeText) {
        $store = $storeText | ConvertFrom-Json
        if ($store.PSObject.Properties['jobs']) {
            foreach ($job in $store.jobs) { $existing[$job.name] = $job }
        }
    }

    $homeChannel = Invoke-InContainer -Arguments @('sh', '-c', 'grep -Eq ''^TELEGRAM_HOME_CHANNEL=.+'' /opt/data/.env') -AllowFailure
    if ($homeChannel.ExitCode -ne 0) {
        Write-Warning 'TELEGRAM_HOME_CHANNEL is not set in .hermes-docker/.env; Telegram deliveries will be blocked by preflight until it is.'
    }

    foreach ($job in $definition.jobs) {
        $skills = @($job.skills | Where-Object { $_ })
        if ($existing.ContainsKey($job.name)) {
            $current = $existing[$job.name]
            $hints = @()
            $currentWorkdir = if ($current.PSObject.Properties['workdir']) { $current.workdir } else { '' }
            if ($job.workdir -and $currentWorkdir -ne $job.workdir) { $hints += "--workdir $($job.workdir)" }
            $currentSkills = if ($current.PSObject.Properties['skills']) { @($current.skills) } else { @() }
            foreach ($skill in $skills) { if ($currentSkills -notcontains $skill) { $hints += "--add-skill $skill" } }
            if ($hints) {
                Write-Warning "cron: '$($job.name)' exists and differs from the repo; kept. To align: hermes cron edit $($current.id) $($hints -join ' ')"
            }
            else {
                Write-Host "cron: '$($job.name)' already exists."
            }
            continue
        }
        $arguments = @('hermes', 'cron', 'create', $job.schedule, $job.prompt,
            '--name', $job.name,
            '--deliver', $job.deliver,
            '--timezone', $job.timezone,
            '--grace-minutes', "$($job.grace_minutes)",
            '--paused')
        if ($job.PSObject.Properties['workdir'] -and $job.workdir) { $arguments += @('--workdir', $job.workdir) }
        foreach ($skill in $skills) { $arguments += @('--skill', $skill) }
        Invoke-InContainer -Arguments $arguments | Out-Null
        Write-Host "cron: '$($job.name)' created (paused)."
    }
    Write-Host 'cron: test with "hermes cron run <id>", then "hermes cron resume <id>". List ids with "hermes cron list --all".'
}

function Enable-Kanban {
    Invoke-InContainer -Arguments @('hermes', 'kanban', 'init') | Out-Null
    Invoke-InContainer -Arguments @('hermes', 'tools', 'enable', 'kanban', '--platform', 'telegram') | Out-Null
    $review = Invoke-InContainer -Arguments @('hermes', 'config', 'get', 'kanban.review_dispatch', '--json') -AllowFailure
    if ($review.Text -notmatch 'false') {
        Write-Warning 'kanban.review_dispatch is not false; run "just sync-docker-runtime-config Import" to apply the safe snapshot.'
    }
    Write-Host 'kanban: board ready and toolset enabled on Telegram. Restart the gateway and send /new in Telegram.'
}

# Workspace first: the personality modes are read from the installed PERSONALITY.yaml.
if (-not $SkipSoul) { Install-Soul }
if (-not $SkipMemory) { Install-Memories }
if (-not $SkipWorkspace) { Install-Workspace }
if (-not $SkipSkills) { Install-Skills }
if (-not $SkipConfig) { Install-Config }
if (-not $SkipCron) { Install-CronJobs }
if ($EnableKanban) { Enable-Kanban }

if ($newFiles.Count -gt 0) {
    Write-Host ''
    Write-Host 'Kept your version of these files; the shipped version is beside each one:'
    $newFiles | ForEach-Object { Write-Host "  $_" }
}
Write-Host ''
Write-Host 'Done. Send /new in Telegram so the next session loads the persona, memory and manual.'
