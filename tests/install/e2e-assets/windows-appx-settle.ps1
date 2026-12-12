# Launching NEW for the leg's own chat, after the update. desktop-smoke.ts must start NEW itself
# (Playwright owns the process to drive the chat, bf75bc25166), so it launches Hermes Agent.exe by
# path, not by AUMID. Right after an App Installer install that path launch can be refused with
# "Access is denied": closing App Installer lets the runner's pending App Installer self-update
# re-register Microsoft.DesktopAppInstaller (RegisterByPackageFamilyName ... ForceTargetApplication
# Shutdown), and run 48940779102's launch was denied 1 s into it. So the leg first waits for
# deployments to settle, and retries a launch denied that way.

function Wait-AppxDeploymentsIdle {
    # Idle: no App Installer window process, the AppX deployment log quiet for -QuietSec, and
    # App Installer's own version the same across two reads that far apart. Bounded; returns
    # whether it settled.
    param([int]$TimeoutSec = 120, [int]$QuietSec = 5)
    $log = 'Microsoft-Windows-AppXDeploymentServer/Operational'
    $read = {
        $last = Get-WinEvent -LogName $log -MaxEvents 1 -ErrorAction SilentlyContinue | Select-Object -First 1
        [pscustomobject]@{
            installer = @(Get-Process -Name 'AppInstaller' -ErrorAction SilentlyContinue).Count
            version   = [string](Get-AppxPackage -Name 'Microsoft.DesktopAppInstaller' | Select-Object -First 1).Version
            lastEvent = if ($last) { $last.TimeCreated } else { [datetime]::MinValue }
        }
    }
    $start = Get-Date
    $deadline = $start.AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        $first = & $read
        if ($first.installer -eq 0 -and $first.lastEvent -lt (Get-Date).AddSeconds(-$QuietSec)) {
            Start-Sleep -Seconds $QuietSec
            $second = & $read
            if ($second.installer -eq 0 -and $second.version -ceq $first.version -and $second.lastEvent -eq $first.lastEvent) {
                Write-Host "  [appx] deployments idle after $([int]((Get-Date) - $start).TotalSeconds)s (App Installer $($second.version))"
                return $true
            }
        }
        Start-Sleep -Seconds 1
    }
    $now = & $read
    Write-Host "::warning title=AppX deployments still active::still active after ${TimeoutSec}s (App Installer processes $($now.installer), version $($now.version), last deployment event $($now.lastEvent.ToString('o'))); launching anyway"
    return $false
}

function Invoke-WithAccessDeniedRetry {
    # Runs -Action; a failure whose receipt says "Access is denied" is retried after a settle
    # wait and a growing backoff, logged each time. Any other failure is rethrown at once.
    param([scriptblock]$Action, [string]$ReceiptPath, [int[]]$BackoffSec = @(15, 30), [scriptblock]$Settle = { Wait-AppxDeploymentsIdle })
    for ($attempt = 1; ; $attempt++) {
        try { & $Action; return }
        catch {
            $failureText = Get-Content -Raw -LiteralPath $ReceiptPath -ErrorAction SilentlyContinue
            if (-not $failureText -or $failureText -notmatch 'Access is denied' -or $attempt -gt $BackoffSec.Count) { throw }
            $wait = $BackoffSec[$attempt - 1]
            Write-Host "::warning title=NEW launch denied::attempt $attempt was refused with Access is denied; settling deployments, then retrying in ${wait}s"
            [void](& $Settle)
            Start-Sleep -Seconds $wait
            Remove-Item -LiteralPath $ReceiptPath -Force
        }
    }
}
