# ============================================================================
# windows-bundled-drive-update.ps1 — drive the REAL in-app update surface of
# the INSTALLED (MSIX) desktop app via UI Automation.
# ============================================================================
# The packaged arm's whole point: a real user trigger starts the update
# against the controlled feed. No Playwright Electron-driver attach (the
# package must run AS INSTALLED, not from a checkout), so this helper drives
# UIA exactly like the reference technique (package-update-acceptance.md):
# the installed Electron UI exposes text and controls once Chromium's
# accessibility engages for a UIA client.
#
# Sequence, each step polled with screenshots into -ProofDir:
#   1. find the Hermes window (by process id, NOT window-title guesswork)
#   2. click the in-app update trigger: the "Update now" button (i18n 'en'
#      updates-overlay: "A new version of Hermes is ready. Update now and
#      Windows will finish it for you."). Names matched case-insensitively
#      on 'update' for the button the app owns; NEVER an internal apply call.
#      A rail row that only opens the update dialog is followed by that
#      dialog's own confirm (Invoke-UpdateTrigger in windows-uia-buttons.ps1).
#   3. when the OS App Installer confirmation window appears, click its
#      Update/Install button (UpdateSettings OnLaunch ShowPrompt=false means
#      it usually does NOT appear; tolerate both), then Yes on the metered-
#      connection warning App Installer shows on a metered network.
#   4. wait for the app processes to exit (the hand-off quits the app) —
#      exit 0 = the trigger was clicked by THIS driver and the app exited.
#
# The driver never launches a new app instance: proving the NEW process
# without driver launch is the parent driver's job (windows-bundled-e2e.ps1).
# ============================================================================

param(
    [Parameter(Mandatory = $true)][int]$OldProcessId,
    [Parameter(Mandatory = $true)][string]$ProofDir,
    [string]$ResultPath = "",
    # How long to keep looking for the in-app button. The OLD chat has already
    # passed, so the UI is up; healthy legs find it in ~12 s on x64 and arm64.
    [int]$ButtonTimeoutSec = 90,
    # How long to wait for the App Installer confirmation dialog, if the OS
    # shows one at all.
    [int]$ConfirmTimeoutSec = 120,
    # How long after that click to watch for App Installer's metered-connection warning, which
    # it shows only on a metered network.
    [int]$MeteredWarningTimeoutSec = 20,
    # How long to wait for the app processes to exit after the click. NEW is published after
    # OLD's chat, so the app stages it after the check and only then quits (arm64: ~3.5 min).
    [int]$ExitTimeoutSec = 420,
    # An OLD without the package-update drain (#168133): once the app has quit, stop the gateway
    # still holding OLD's package (windows-old-gateway-stop.ps1), then confirm App Installer.
    [switch]$StopOldGatewayAfterExit,
    [string]$OldInstallLocation = '',
    [string]$OldStampPath = '',
    [string]$OldManifestPath = '',
    [string]$OldIdentity = '',
    [string]$OldVersion = ''
)

$ErrorActionPreference = "Stop"
if ($env:GITHUB_ACTIONS -ne 'true') { throw 'Disposable CI runner required' }
$oldProcess = Get-Process -Id $OldProcessId
$oldBirth = $oldProcess.StartTime
$ProcessName = $oldProcess.ProcessName
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false

Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
Add-Type -AssemblyName System.Windows.Forms, System.Drawing
. (Join-Path $PSScriptRoot 'windows-uia-buttons.ps1')

New-Item -ItemType Directory -Path $ProofDir -Force | Out-Null
if (-not $ResultPath) { $ResultPath = Join-Path $ProofDir "drive-update-result.json" }

function Save-Shot([string]$Name) {
    try {
        $b = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
        $bmp = New-Object System.Drawing.Bitmap($b.Width, $b.Height)
        $g = [System.Drawing.Graphics]::FromImage($bmp)
        $g.CopyFromScreen($b.Location, [System.Drawing.Point]::Empty, $b.Size)
        $bmp.Save((Join-Path $ProofDir "$Name.png"), [System.Drawing.Imaging.ImageFormat]::Png)
        $g.Dispose(); $bmp.Dispose()
    } catch { Write-Host "  [uia] screenshot $Name failed: $($_.Exception.Message)" }
}

function Get-AppPids {
    $current = Get-Process -Id $OldProcessId -ErrorAction SilentlyContinue
    if ($current -and $current.StartTime -eq $oldBirth) { return @($OldProcessId) }
    return @()
}

# UIA element helpers --------------------------------------------------------

function Find-AppWindow {
    param([int[]]$Pids)
    if (-not $Pids -or $Pids.Count -eq 0) { return $null }
    $root = [System.Windows.Automation.AutomationElement]::RootElement
    $cond = New-Object System.Windows.Automation.PropertyCondition(
        [System.Windows.Automation.AutomationElement]::ProcessIdProperty, $Pids[0])
    # The process hosts several top-level windows (main + hidden helpers);
    # prefer one with a window handle (visible).
    $wins = $root.FindAll([System.Windows.Automation.TreeScope]::Children, $cond)
    foreach ($w in $wins) {
        if ($w.Current.NativeWindowHandle -ne 0) { return $w }
    }
    if ($wins.Count -gt 0) { return $wins[0] }
    return $null
}

# 1. the in-app Update trigger ------------------------------------------------

Write-Host "[uia] waiting for the $ProcessName window and its Update now button (up to ${ButtonTimeoutSec}s) ..."
$pids = Get-AppPids
if ($pids.Count -eq 0) { throw "no $ProcessName process is running - the install phase must leave the OLD app running" }

$lastNavigation = ''
$shots = 0
$clicks = @(Invoke-UpdateTrigger -TimeoutSec $ButtonTimeoutSec -GetWindow { Find-AppWindow -Pids (Get-AppPids) } -Press {
        param($hit)
        $script:shots++
        Save-Shot ("01-before-update-click-{0}" -f $script:shots)
        Write-Host "  [uia] clicking button '$($hit.Name)'"
        $ok = Invoke-Button $hit.Element
        if (-not $ok) { Write-Host "  [uia] invoke pattern unavailable; retrying" }
        $ok
    } -Navigate {
        param($navigation)
        if ($navigation.Name -cne $script:lastNavigation) { Write-Host "  [uia] navigating: '$($navigation.Name)'" }
        $script:lastNavigation = $navigation.Name
        [void](Invoke-Button $navigation.Element)
    })
if ($clicks.Count -eq 0) {
    Save-Shot "zz-no-update-button"
    throw "never found an invokable Update button in the $ProcessName UI after $ButtonTimeoutSec s"
}
$clicked = @{ Name = $clicks[-1] }
Write-Host "  [uia] in-app update trigger clicked: $($clicks -join ' -> ')"

# 2'. an OLD without the drain: wait for the app to quit, stop its gateway, then confirm ------
#
# OLD's relaunch waiter (apps/desktop/scripts/update-relaunch-waiter.ps1 at v1.0.0..v1.0.2) polls
# for the app to exit every 500 ms, tries the staged registration 5 times 1 s apart while it
# fails with 0x80073D02, then opens the App Installer descriptor and waits up to 900 s for the
# version to change before it launches NEW. A user's `hermes gateway stop` cannot beat those ~5 s,
# so the stop lands in the App Installer window's wait, and Install there completes the update.

function Close-CliLaunchPrompt {
    # A CLI launched with NEW in the feed waits behind App Installer's "Open now / Finish
    # updating" prompt; once the gateway is stopped another way, that launch is not wanted.
    $root = [System.Windows.Automation.AutomationElement]::RootElement
    $ids = @(Get-Process -Name 'AppInstaller' -ErrorAction SilentlyContinue | ForEach-Object { $_.Id })
    $hit = if ($ids.Count) { Find-WindowButton -Root $root -ProcessIds $ids -Patterns @('^Open [Nn]ow$') } else { $null }
    if (-not $hit) { return $false }
    $walker = [System.Windows.Automation.TreeWalker]::ControlViewWalker
    $window = $hit.Element
    while ($true) {
        $parent = $walker.GetParent($window)
        if (-not $parent -or [System.Windows.Automation.Automation]::Compare($parent, $root)) { break }
        $window = $parent
    }
    $pattern = $null
    if (-not $window.TryGetCurrentPattern([System.Windows.Automation.WindowPattern]::Pattern, [ref]$pattern)) { return $false }
    $pattern.Close()
    return $true
}

if ($StopOldGatewayAfterExit) {
    Write-Host "[uia] waiting for $ProcessName to quit before stopping OLD's gateway (up to ${ExitTimeoutSec}s) ..."
    $eDeadline = (Get-Date).AddSeconds($ExitTimeoutSec)
    while ((Get-AppPids).Count -gt 0 -and (Get-Date) -lt $eDeadline) { Start-Sleep -Milliseconds 500 }
    if ((Get-AppPids).Count -gt 0) {
        Save-Shot "zz-app-never-exited"
        throw "the $ProcessName process never exited after the update trigger ($ExitTimeoutSec s)"
    }
    Save-Shot "04-app-exited"
    Write-Host "  [uia] OLD app quit for the package swap"
    # Electron's helpers and the app's backend exit just after the main process.
    Start-Sleep -Seconds 3
    $stamp = Get-Content -Raw -LiteralPath $OldStampPath | ConvertFrom-Json
    $gatewayStop = & (Join-Path $PSScriptRoot 'windows-old-gateway-stop.ps1') -Mode Stop -OldInstallLocation $OldInstallLocation `
        -Stamp $stamp -Manifest ([xml](Get-Content -Raw -LiteralPath $OldManifestPath)) -ProofDir $ProofDir
    Save-Shot "05-old-gateway-stopped"
    if ($gatewayStop -eq 'kill' -and (Close-CliLaunchPrompt)) {
        Write-Host "  [uia] closed App Installer's prompt that held OLD's CLI launch"
        Save-Shot "05b-cli-prompt-closed"
    }
    $current = Get-AppxPackage -Name $OldIdentity | Select-Object -First 1
    $pressed = @()
    if ($current -and $current.Version.ToString() -cne $OldVersion) {
        $completion = 'waiter-retry'
    } else {
        Write-Host "[uia] watching for the App Installer window OLD's waiter opened (up to ${ConfirmTimeoutSec}s) ..."
        $pressed = @(Confirm-AppInstallerPrompt -Root ([System.Windows.Automation.AutomationElement]::RootElement) `
            -GetProcessIds { Get-Process -Name "AppInstaller" -ErrorAction SilentlyContinue | ForEach-Object { $_.Id } } `
            -PromptTimeoutSec $ConfirmTimeoutSec -WarningTimeoutSec $MeteredWarningTimeoutSec -Press {
                param($hit)
                Save-Shot $(if ($hit.Name -eq 'Yes') { "06-appinstaller-metered-warning" } else { "06-appinstaller-install" })
                Write-Host "  [uia] App Installer window: clicking '$($hit.Name)'"
                Invoke-Button $hit.Element
            })
        $completion = if ($pressed.Count) { 'appinstaller-install' } else { 'none' }
    }
    Write-Host "::notice title=OLD update route::gateway stop: $gatewayStop; update completed through: $completion"
    Save-Shot "07-after-confirm"
    @{ ok = ($completion -ne 'none'); clicked = $clicked.Name; clicks = $clicks; appInstallerConfirmed = ($pressed.Count -gt 0); appInstallerPressed = $pressed;
       exited = $true; gatewayStop = $gatewayStop; completion = $completion } |
        ConvertTo-Json | Set-Content -LiteralPath $ResultPath -Encoding UTF8
    if ($completion -eq 'none') { throw "OLD's waiter neither registered NEW nor opened an App Installer window to Install from" }
    exit 0
}

# 2. the OS App Installer confirmation, if the OS shows one -------------------

Write-Host "[uia] watching for an App Installer confirmation (up to ${ConfirmTimeoutSec}s) ..."
# The app quits before App Installer opens; keep watching its confirmation.
$pressed = @(Confirm-AppInstallerPrompt -Root ([System.Windows.Automation.AutomationElement]::RootElement) `
    -GetProcessIds { Get-Process -Name "AppInstaller" -ErrorAction SilentlyContinue | ForEach-Object { $_.Id } } `
    -PromptTimeoutSec $ConfirmTimeoutSec -WarningTimeoutSec $MeteredWarningTimeoutSec -Press {
        param($hit)
        Save-Shot $(if ($hit.Name -eq 'Yes') { "02-appinstaller-metered-warning" } else { "02-appinstaller-confirm" })
        Write-Host "  [uia] App Installer dialog: clicking '$($hit.Name)'"
        Invoke-Button $hit.Element
    })
$confirmed = $pressed.Count -gt 0
if ($pressed -contains 'Yes') { Write-Host "  [uia] App Installer metered-connection warning accepted" }
if ($confirmed) { Write-Host "  [uia] App Installer confirmation clicked" }
else { Write-Host "  [uia] no App Installer dialog appeared (OnLaunch ShowPrompt=false + real source registration): ok" }
Save-Shot "03-after-trigger"

# 3. wait for the app to exit (the hand-off quits it; never kill it here) -----

Write-Host "[uia] waiting for $ProcessName to exit (up to ${ExitTimeoutSec}s) ..."
$eDeadline = (Get-Date).AddSeconds($ExitTimeoutSec)
while ((Get-Date) -lt $eDeadline) {
    if ((Get-AppPids).Count -eq 0) {
        Save-Shot "04-app-exited"
        Write-Host "  [uia] OLD app exited for the package swap"
        @{ ok = $true; clicked = $clicked.Name; clicks = $clicks; appInstallerConfirmed = [bool]$confirmed; appInstallerPressed = $pressed; exited = $true } |
            ConvertTo-Json | Set-Content -LiteralPath $ResultPath -Encoding UTF8
        exit 0
    }
    Start-Sleep -Seconds 5
}
Save-Shot "zz-app-never-exited"
@{ ok = $false; clicked = $clicked.Name; clicks = $clicks; appInstallerConfirmed = [bool]$confirmed; appInstallerPressed = $pressed; exited = $false } |
    ConvertTo-Json | Set-Content -LiteralPath $ResultPath -Encoding UTF8
throw "the $ProcessName process never exited after the update trigger ($ExitTimeoutSec s) - a surviving process would hold package files during the swap"
