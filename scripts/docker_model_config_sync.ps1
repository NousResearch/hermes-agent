[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [ValidateSet('Export', 'Import')]
    [string]$Direction,
    [string]$Container = 'hermes'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$snapshotPath = Join-Path $repoRoot 'docker\hermes-model-config.yaml'
$modelPattern = '^[A-Za-z0-9][A-Za-z0-9._:+/-]*$'
$providerPattern = '^[A-Za-z0-9_-]+$'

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

function Invoke-HermesModelConfigGet {
    $output = Invoke-HermesConfig -Arguments @('get', 'model')
    $text = $output -join "`n"
    $defaultMatch = [regex]::Match($text, '(?m)^default:\s*(\S+)\s*$')
    $providerMatch = [regex]::Match($text, '(?m)^provider:\s*(\S+)\s*$')
    if (-not $defaultMatch.Success -or -not $providerMatch.Success) {
        throw 'The active config must have model.default and model.provider set before export.'
    }

    return @{
        Default = $defaultMatch.Groups[1].Value
        Provider = $providerMatch.Groups[1].Value
    }
}

if ($Direction -eq 'Export') {
    $modelConfig = Invoke-HermesModelConfigGet
    if ($modelConfig.Default -notmatch $modelPattern -or $modelConfig.Provider -notmatch $providerPattern) {
        throw 'The active model/provider contains unsupported characters; refusing to write the sync file.'
    }

    $content = @(
        '# Safe to version: model routing only. Keep API keys in %USERPROFILE%\.hermes\.env.'
        'model:'
        "  default: $($modelConfig.Default)"
        "  provider: $($modelConfig.Provider)"
    ) -join "`n"
    [System.IO.File]::WriteAllText($snapshotPath, "$content`n", [System.Text.UTF8Encoding]::new($false))
    Write-Host "Exported model routing to $snapshotPath. Commit and push this file to sync it with GitHub."
    exit 0
}

$snapshot = Get-Content -LiteralPath $snapshotPath -Raw
$defaultMatch = [regex]::Match($snapshot, '(?m)^\s{2}default:\s*([A-Za-z0-9][A-Za-z0-9._:+/-]*)\s*$')
$providerMatch = [regex]::Match($snapshot, '(?m)^\s{2}provider:\s*([A-Za-z0-9_-]+)\s*$')
if (-not $defaultMatch.Success -or -not $providerMatch.Success) {
    throw "The safe model snapshot at '$snapshotPath' must contain model.default and model.provider."
}

Invoke-HermesConfig -Arguments @('set', 'model.default', $defaultMatch.Groups[1].Value) | Out-Null
Invoke-HermesConfig -Arguments @('set', 'model.provider', $providerMatch.Groups[1].Value) | Out-Null
Write-Host "Applied model routing from $snapshotPath to container '$Container'."
