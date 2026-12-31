#!/usr/bin/env pwsh
<#
.SYNOPSIS
    Windows entry point for the canonical hermes-agent test runner.

.DESCRIPTION
    Delegates to scripts/run_tests.sh through Bash so Windows uses the same
    managed test-environment provisioning (run-in-hermes-env / PM test env),
    child-environment allowlist, deterministic variables, and per-file
    subprocess runner as every other host. This wrapper keeps no environment
    selection or credential-filtering logic of its own.

    Requires Bash (Git for Windows provides it; WSL works too).

    Usage:
      scripts\run_tests.ps1                          # full suite
      scripts\run_tests.ps1 tests\agent\              # one directory
      scripts\run_tests.ps1 --tb=long -v              # pass-through pytest args
#>

param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$pytestArgs
)

$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$candidates = @()
$bashCommand = Get-Command bash.exe -ErrorAction SilentlyContinue
if ($bashCommand) { $candidates += $bashCommand.Source }
if ($env:ProgramFiles) {
    $candidates += (Join-Path $env:ProgramFiles "Git\bin\bash.exe")
    $candidates += (Join-Path $env:ProgramFiles "Git\usr\bin\bash.exe")
}
if (${env:ProgramFiles(x86)}) {
    $candidates += (Join-Path ${env:ProgramFiles(x86)} "Git\bin\bash.exe")
}
if ($env:LOCALAPPDATA) {
    $candidates += (Join-Path $env:LOCALAPPDATA "Programs\Git\bin\bash.exe")
}
$bash = $candidates | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -First 1

if (-not $bash) {
    Write-Error "scripts/run_tests.ps1 needs Bash (Git for Windows or WSL). Install Git for Windows, or run scripts/run_tests.sh from Bash."
    exit 1
}

$consoleEncoding = [System.Text.Encoding]::UTF8
if ([Console]::IsOutputRedirected -eq $false) {
    try {
        [Console]::OutputEncoding = $consoleEncoding
        $OutputEncoding = $consoleEncoding
    } catch {
        # Non-interactive hosts may not expose a console; keep going.
    }
}

Push-Location $repoRoot
try {
    & $bash "scripts/run_tests.sh" @pytestArgs
    $exitCode = $LASTEXITCODE
} finally {
    Pop-Location
}

exit $exitCode
