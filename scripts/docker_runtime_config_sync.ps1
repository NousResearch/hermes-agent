[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [ValidateSet('Export', 'Import')]
    [string]$Direction,
    [string]$Container = ''
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not $Container) {
    # Resolve the gateway service (named tars-gateway in docker-compose.windows.yml); -Container overrides.
    $composeFile = Join-Path $repoRoot 'docker-compose.windows.yml'
    $Container = (& docker compose -f $composeFile ps -q gateway 2>$null | Select-Object -First 1)
    if (-not $Container) {
        throw "The gateway service from '$composeFile' is not running. Start it or pass -Container."
    }
    $Container = "$Container".Trim()
}
$snapshotPath = Join-Path $repoRoot 'docker\hermes-runtime-config.json'
$safeConfigKeys = @(
    'model.default',
    'model.provider',
    'model.base_url',
    'model.context_length',
    'model.ollama_num_ctx',
    'agent.reasoning_effort',
    'terminal.backend',
    'approvals.mode',
    'approvals.timeout',
    'approvals.cron_mode',
    'approvals.single_query_mode',
    'approvals.unattended_mode',
    'approvals.smart_policy',
    'approvals.denial_breaker_threshold',
    'approvals.mcp_reload_confirm',
    'approvals.destructive_slash_confirm',
    'cron.mirror_delivery',
    'security.allow_private_urls',
    'security.redact_secrets',
    'security.redact_phone_numbers',
    'security.protected_instruction_files',
    'security.allow_lazy_installs',
    'skills.guard_agent_created',
    'skills.write_approval',
    'skills.creation_nudge_interval',
    'memory.write_approval',
    'memory.provider',
    'plugins.auto_apply',
    'tool_loop_guardrails.warnings_enabled',
    'tool_loop_guardrails.hard_stop_enabled',
    'tool_loop_guardrails.non_interactive_hard_stop_enabled',
    'tool_loop_guardrails.hard_stop_after.exact_failure',
    'tool_loop_guardrails.hard_stop_after.same_tool_failure',
    'tool_loop_guardrails.hard_stop_after.idempotent_no_progress',
    'tool_loop_guardrails.loop_caps.max_web_searches',
    'tool_loop_guardrails.loop_caps.max_subagents',
    'kanban.review_dispatch',
    'tool_budget.mcp_result_size_chars'
)

function Invoke-HermesConfig {
    param([Parameter(Mandatory)][string[]]$Arguments)

    $previousErrorAction = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        $output = & docker exec $Container hermes config @Arguments 2>&1
        $exitCode = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $previousErrorAction
    }
    if ($exitCode -ne 0) {
        $command = $Arguments -join ' '
        throw "Hermes config $command failed in container '$Container'."
    }

    return $output
}

function Get-SnapshotValue {
    param([Parameter(Mandatory)]$Snapshot, [Parameter(Mandatory)][string]$Key)

    if ($Snapshot -is [System.Collections.IDictionary]) {
        return $Snapshot[$Key]
    }
    return $Snapshot.PSObject.Properties[$Key].Value
}

function Assert-SafeSnapshot {
    param([Parameter(Mandatory)]$Snapshot)

    foreach ($key in $safeConfigKeys) {
        if ($null -eq (Get-SnapshotValue -Snapshot $Snapshot -Key $key)) {
            throw "The safe runtime snapshot is missing '$key'."
        }
    }
    if ((Get-SnapshotValue $Snapshot 'model.default') -notmatch '^[A-Za-z0-9][A-Za-z0-9._:+/-]*$' -or
        (Get-SnapshotValue $Snapshot 'model.provider') -notmatch '^[A-Za-z0-9_-]+$') {
        throw 'The model/provider contains unsupported characters.'
    }
    # Plain endpoint without credentials, query or fragment: this snapshot is published on GitHub.
    if ((Get-SnapshotValue $Snapshot 'model.base_url') -notmatch '^https?://[A-Za-z0-9.-]+(:\d{1,5})?(/[A-Za-z0-9._~/-]*)?$') {
        throw 'model.base_url must be a plain http(s) endpoint without credentials, query or fragment.'
    }
    foreach ($key in @('model.context_length', 'model.ollama_num_ctx')) {
        $ctx = Get-SnapshotValue $Snapshot $key
        if ($ctx -isnot [ValueType] -or $ctx -is [bool] -or $ctx -lt 2048 -or $ctx -gt 1048576) {
            throw "'$key' must be an integer context window between 2048 and 1048576."
        }
    }
    # false disables thinking. The string 'none' cannot be used: `hermes config set` turns it into
    # null, which resolves to the default (medium) and would silently re-enable thinking.
    $effort = Get-SnapshotValue $Snapshot 'agent.reasoning_effort'
    if (-not ($effort -is [bool] -and -not $effort) -and $effort -notin @('minimal', 'low', 'medium', 'high', 'xhigh', 'max')) {
        throw "agent.reasoning_effort must be false or an effort level (minimal..max), not '$effort'."
    }
    if ((Get-SnapshotValue $Snapshot 'terminal.backend') -ne 'local') {
        throw 'This container profile keeps terminal execution inside its Docker runtime.'
    }
    if ((Get-SnapshotValue $Snapshot 'approvals.mode') -notin @('smart', 'manual')) {
        throw 'Refusing to import approvals.mode off; this profile keeps dangerous-command approvals enabled.'
    }
    foreach ($key in @('approvals.cron_mode', 'approvals.single_query_mode', 'approvals.unattended_mode')) {
        if ((Get-SnapshotValue $Snapshot $key) -ne 'deny') {
            throw "Refusing to enable unattended dangerous commands through '$key'."
        }
    }
    foreach ($key in @('security.redact_secrets', 'security.protected_instruction_files', 'skills.guard_agent_created', 'tool_loop_guardrails.hard_stop_enabled', 'tool_loop_guardrails.non_interactive_hard_stop_enabled')) {
        if ((Get-SnapshotValue $Snapshot $key) -ne $true) {
            throw "Refusing to disable required protection '$key'."
        }
    }
    foreach ($key in @('security.allow_private_urls', 'plugins.auto_apply')) {
        if ((Get-SnapshotValue $Snapshot $key) -ne $false) {
            throw "Refusing to enable '$key' in the safe runtime profile."
        }
    }
    # Only local-first memory providers; a cloud provider would send every turn off the machine.
    if ((Get-SnapshotValue $Snapshot 'memory.provider') -notin @('', 'holographic')) {
        throw "Refusing memory.provider '$((Get-SnapshotValue $Snapshot 'memory.provider'))'; this profile allows only '' (built-in only) or 'holographic'."
    }
    if ((Get-SnapshotValue $Snapshot 'approvals.smart_policy').Length -gt 4096) {
        throw 'The smart-approval policy is too long; refusing to import it.'
    }
    $searchCap = Get-SnapshotValue $Snapshot 'tool_loop_guardrails.loop_caps.max_web_searches'
    $agentCap = Get-SnapshotValue $Snapshot 'tool_loop_guardrails.loop_caps.max_subagents'
    if ($searchCap -lt 1 -or $searchCap -gt 20 -or $agentCap -lt 1 -or $agentCap -gt 8) {
        throw 'Refusing unbounded or excessive per-turn search/subagent caps.'
    }
    $mcpResultCap = Get-SnapshotValue $Snapshot 'tool_budget.mcp_result_size_chars'
    if ($mcpResultCap -lt 4000 -or $mcpResultCap -gt 100000) {
        throw 'Refusing an MCP result cap outside 4000..100000 characters.'
    }
}

if ($Direction -eq 'Export') {
    $snapshot = [ordered]@{}
    foreach ($key in $safeConfigKeys) {
        $output = @(Invoke-HermesConfig -Arguments @('get', $key, '--json'))
        $jsonLine = $output |
            ForEach-Object { "$($_)".Trim() } |
            Where-Object { $_ -match '^("(?:[^"\\]|\\.)*"|true|false|null|-?\d+(?:\.\d+)?)$' } |
            Select-Object -Last 1
        if (-not $jsonLine) {
            throw "Could not parse safe config value '$key' from the running container."
        }
        $snapshot[$key] = ConvertFrom-Json -InputObject $jsonLine
    }

    Assert-SafeSnapshot -Snapshot $snapshot
    $content = ConvertTo-Json -InputObject $snapshot -Depth 20
    [System.IO.File]::WriteAllText($snapshotPath, "$content`n", [System.Text.UTF8Encoding]::new($false))
    Write-Host "Exported allowlisted runtime settings to $snapshotPath. Commit and push this safe file to sync it with GitHub."
    exit 0
}

$snapshot = Get-Content -LiteralPath $snapshotPath -Raw | ConvertFrom-Json
$properties = @($snapshot.PSObject.Properties)
if (-not $properties.Count) {
    throw "The runtime config snapshot at '$snapshotPath' is empty."
}
foreach ($property in $properties) {
    if ($property.Name -notin $safeConfigKeys) {
        throw "Refusing unapproved runtime config key '$($property.Name)' in the snapshot."
    }
}
Assert-SafeSnapshot -Snapshot $snapshot

foreach ($property in $properties) {
    if ($property.Value -is [string]) {
        $value = $property.Value
    }
    else {
        $value = ConvertTo-Json -InputObject $property.Value -Compress -Depth 20
    }
    Invoke-HermesConfig -Arguments @('set', $property.Name, $value) | Out-Null
}
Write-Host "Applied $($properties.Count) allowlisted settings from $snapshotPath to container '$Container'."
