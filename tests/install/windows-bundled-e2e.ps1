# Native package replacement acceptance. Never run on a developer desktop.
param(
    [string]$ManifestUrl,
    [ValidateSet('x64','arm64')][string]$Arch = 'x64'
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
if ($env:GITHUB_ACTIONS -ne 'true' -or $env:OS -ne 'Windows_NT') { throw 'Disposable Windows Actions runner required' }
$Repo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
$Assets = Join-Path $PSScriptRoot 'e2e-assets'
if (-not $ManifestUrl) { throw 'ManifestUrl is required for ordinary package updates' }
$Work = Join-Path $env:RUNNER_TEMP 'hermes-bundled-update'
if (Test-Path $Work) { throw "Refusing to reuse $Work" }
$Proof = Join-Path $Work 'proof'
$LegStart = Get-Date
New-Item -ItemType Directory -Path $Proof -Force | Out-Null
$env:HERMES_HOME = Join-Path $Work 'home'
New-Item -ItemType Directory -Path $env:HERMES_HOME | Out-Null
$env:HERMES_DESKTOP_USER_DATA_DIR = Join-Path $Work 'electron-user-data'
$env:HOME = Join-Path $Work 'os-home'
New-Item -ItemType Directory -Path $env:HOME | Out-Null
. (Join-Path $Assets 'desktop-smoke-windows.ps1')
$Node = if ($env:HERMES_E2E_NODE) { $env:HERMES_E2E_NODE } else { (Get-Command node.exe).Source }
function Run-Node([string[]]$Argv) {
    & $Node @Argv
    if ($LASTEXITCODE -ne 0) { throw "Node failed: $($Argv[0])" }
}
# v1.0.3's own waiter dies with its package, so NEW installs but nothing reopens Hermes
# (tests/install/KNOWN_FAILURES.md). Only that exact release, this method pair, this assertion and
# this attempt's evidence classify it: the waiter log was rotated before the click, the AppX events
# start at the click, and the waiter must name the OLD process this leg drove as its parent.
function Get-KnownRelaunchFailure([string]$Message, $OldSide, $NewSide, [int]$OldPid, [datetime]$Since, [string]$OldInstallLocation) {
    $evidence = Join-Path $Proof 'update-evidence'
    try { & (Join-Path $Assets 'windows-update-evidence.ps1') -OutDir $evidence -Since $Since -Identity $OldSide.identity -OldInstallLocation $OldInstallLocation }
    catch { Write-Host "  [evidence] collection failed: $($_.Exception.Message)"; return $null }
    @{ old=$OldSide.commit; current=$NewSide.commit; old_ref=$OldSide.tag; old_pid=$OldPid } |
        ConvertTo-Json | Set-Content -LiteralPath (Join-Path $Work 'known-failure-state.json') -Encoding UTF8
    $classification = & $Node (Join-Path $Assets 'known-failures.cjs') $Work 'packaged-app' 'open-app-update' $Message 'windows-bundled'
    if ($LASTEXITCODE -ne 0) { return $null }
    $receipt = ($classification | Out-String) | ConvertFrom-Json
    Write-Host "KNOWN FAILURE [$($receipt.id)]: $($receipt.title)"
    Write-Host "  $($receipt.explanation)"
    return $receipt
}
# Every way NEW starts after the update (v1.0.4+'s waiter relaunches through Task Scheduler, a
# Start launch goes through Explorer) gets the user's registry environment, not this process's.
# So the sandbox goes to HKCU\Environment before the update is triggered; the raw prior values
# and kinds are restored in finally. Each .NET write broadcasts WM_SETTINGCHANGE "Environment"
# (1 s per-window timeout), which refreshes Explorer's copy.
$SandboxEnvNames = @('HERMES_HOME', 'HERMES_DESKTOP_USER_DATA_DIR', 'HOME')
$PriorUserEnv = $null
function Publish-SandboxEnv {
    $key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment')
    $script:PriorUserEnv = @{}
    try {
        foreach ($name in $SandboxEnvNames) {
            $script:PriorUserEnv[$name] = if ($key -and $null -ne $key.GetValue($name, $null, 'DoNotExpandEnvironmentNames')) {
                @{ value=$key.GetValue($name, $null, 'DoNotExpandEnvironmentNames'); kind=$key.GetValueKind($name) }
            } else { $null }
        }
    } finally { if ($key) { $key.Dispose() } }
    foreach ($name in $SandboxEnvNames) {
        [Environment]::SetEnvironmentVariable($name, [Environment]::GetEnvironmentVariable($name, 'Process'), 'User')
    }
}
function Restore-UserEnv {
    $key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
    try {
        foreach ($name in $script:PriorUserEnv.Keys) {
            $prior = $script:PriorUserEnv[$name]
            if ($prior) { $key.SetValue($name, $prior.value, $prior.kind) } else { $key.DeleteValue($name, $false) }
        }
    } finally { $key.Dispose() }
    # One broadcast for the raw writes above: deleting a throwaway name makes .NET notify Explorer.
    [Environment]::SetEnvironmentVariable('HERMES_E2E_ENV_RESTORED', $null, 'User')
}
# What a user does when Hermes did not come back after an update: open it from Start. Explorer
# resolves the package's AppsFolder entry (AUMID = family!applicationId) as the Start menu does.
function Open-FromStart($Side, $Installed) {
    $aumid = "$($Installed.package.PackageFamilyName)!$($Side.applicationId)"
    Write-Host "  [start] opening Hermes from its Start entry: shell:AppsFolder\$aumid"
    Start-Process -FilePath (Join-Path $env:WINDIR 'explorer.exe') -ArgumentList "shell:AppsFolder\$aumid"
    $deadline = (Get-Date).AddMinutes(3)
    do {
        $rows = Main-Processes $Installed.exe
        if ($rows.Count -eq 1) { return ,$rows }
        Start-Sleep -Seconds 2
    } while ((Get-Date) -lt $deadline)
    throw "Hermes did not start from its Start entry ($aumid) after the update"
}
$Helper = Join-Path $Assets 'windows-bundled-helpers.mjs'
# Pin the manifest only. OLD is the published bundle: App Installer streams just this
# architecture's package from the CDN (the path users take) instead of the leg pre-downloading
# both multi-GB universal bundles. NEW is fresh on the CDN, so it downloads (SHA-256 checked while
# streaming, ranged with retries) in the background while OLD installs and chats.
$ManifestPath = Join-Path $Work 'bundle-inputs.json'
# Early start (stable release): the leg begins at admit time with only the published OLD row, and
# installs and seeds OLD while the builds run. NEW is pinned once the job named by
# BUNDLE_AWAIT_CHECK has staged its manifest, whose OLD must equal the row installed here.
$EarlyStart = [bool]$env:BUNDLE_BASELINE_ROW
$NewLegReserveSeconds = 1800
if ($EarlyStart) {
    if (-not $env:BUNDLE_AWAIT_CHECK) { throw 'An early-started leg needs BUNDLE_AWAIT_CHECK' }
    $OldPinPath = Join-Path $Work 'bundle-old.json'
    Run-Node @($Helper, 'pin-old', '--arch', $Arch, '--out', $OldPinPath)
    $PinPath = $OldPinPath
} else {
    Run-Node @($Helper, 'pin', '--manifest-url', $ManifestUrl, '--arch', $Arch, '--out', $ManifestPath)
    $PinPath = $ManifestPath
}
$m = Get-Content -Raw -LiteralPath $PinPath | ConvertFrom-Json
if (Get-AppxPackage -Name $m.old.identity) { throw 'Package identity is already installed; refusing to modify it' }
Add-Type -AssemblyName System.IO.Compression.FileSystem
# The download already proved the pinned SHA-256 and Windows enforces the signature at install;
# this reads only the bundle manifest so a wrong identity fails before App Installer runs.
function Assert-Bundle($Side, [string]$Artifact) {
    $zip = [IO.Compression.ZipFile]::OpenRead($Artifact)
    try {
        $entry = $zip.GetEntry('AppxMetadata/AppxBundleManifest.xml')
        if (-not $entry) { throw 'Not an MSIX bundle' }
        $reader = New-Object IO.StreamReader($entry.Open())
        try { [xml]$xml = $reader.ReadToEnd() } finally { $reader.Dispose() }
        if ($xml.Bundle.Identity.Name -cne $Side.identity -or $xml.Bundle.Identity.Publisher -cne $Side.publisher -or $xml.Bundle.Identity.Version -cne $Side.version) { throw 'Bundle identity disagrees with pinned manifest' }
        if (-not @($xml.Bundle.Packages.Package | Where-Object { $_.Architecture -eq $Arch }).Count) { throw 'Requested architecture absent from bundle' }
    } finally { $zip.Dispose() }
}
function Start-Download([string]$Slot) {
    $target = Join-Path $Feed "$Slot.msixbundle"
    $process = Start-Process -FilePath $Node -ArgumentList @('"'+$Helper+'"', 'download', '--manifest', '"'+$PinPath+'"', '--slot', $Slot, '--out', '"'+$target+'"') -PassThru -RedirectStandardOutput (Join-Path $Proof "download-$Slot.log") -RedirectStandardError (Join-Path $Proof "download-$Slot-error.log")
    # Start-Process returns a process with no open handle; once it exits, ExitCode reads as $null.
    $null = $process.Handle
    return @{ process=$process; path=$target; slot=$Slot }
}
function Wait-Download($Download, $Side, [int]$Minutes) {
    if (-not $Download.process.WaitForExit($Minutes * 60000)) {
        Stop-Process -Id $Download.process.Id -ErrorAction SilentlyContinue
        throw "$($Download.slot) bundle download did not finish within $Minutes min"
    }
    Get-Content -LiteralPath (Join-Path $Proof "download-$($Download.slot)-error.log") -ErrorAction SilentlyContinue | ForEach-Object { Write-Host "  [download $($Download.slot)] $_" }
    if ($Download.process.ExitCode -ne 0) { throw "$($Download.slot) bundle download failed" }
    Assert-Bundle $Side $Download.path
}

function Installed($Side) {
    $packages = @(Get-AppxPackage -Name $Side.identity)
    if ($packages.Count -ne 1) { throw 'Expected exactly one installed package' }
    $pkg = $packages[0]
    if ($pkg.Version.ToString() -cne $Side.version -or $pkg.Publisher -cne $Side.publisher -or $pkg.Architecture.ToString() -ine $Arch) { throw 'Installed package identity/version/architecture mismatch' }
    $stampPath = Join-Path $pkg.InstallLocation 'app\resources\install-stamp.json'
    $stamp = Get-Content -Raw -LiteralPath $stampPath | ConvertFrom-Json
    if ($stamp.commit -cne $Side.commit -or $stamp.tag -cne $Side.tag -or $stamp.payload -cne 'bundled') { throw 'Installed payload provenance mismatch' }
    $xml = Get-AppxPackageManifest -Package $pkg.PackageFullName
    $application = @($xml.Package.Applications.Application | Where-Object { $_.Id -ceq $Side.applicationId })
    if ($application.Count -ne 1) { throw 'Installed applicationId missing' }
    $exe = Join-Path $pkg.InstallLocation $application[0].Executable
    if (-not (Test-Path -LiteralPath $exe)) { throw 'Installed executable missing' }
    return @{ package=$pkg; exe=$exe; stamp=$stamp }
}
$Feed = Join-Path $Work 'feed'
New-Item -ItemType Directory -Path $Feed | Out-Null
$newDownload = if ($EarlyStart) { $null } else { Start-Download 'new' }
$PortFile = Join-Path $Work 'feed-url'
$server = Start-Process -FilePath $Node -ArgumentList @('"'+$Helper+'"', 'serve', '--feed', '"'+$Feed+'"', '--port-file', '"'+$PortFile+'"') -PassThru -RedirectStandardOutput (Join-Path $Proof 'feed.log') -RedirectStandardError (Join-Path $Proof 'feed-error.log')
$installed = $false
$old = $null
$mock = $null
$oldDriver = $null
$passed = $false
$loopbackExempted = $false
try {
    # App Installer must reach the 127.0.0.1 feed (windows-appinstaller-loopback.ps1 says why).
    $loopbackExempted = & (Join-Path $Assets 'windows-appinstaller-loopback.ps1') -Action Add
    $deadline = (Get-Date).AddSeconds(20)
    while (-not (Test-Path $PortFile)) {
        if ($server.HasExited -or (Get-Date) -gt $deadline) { throw 'Feed failed to start' }
        Start-Sleep -Milliseconds 200
    }
    $baseUrl = (Get-Content -Raw $PortFile).Trim()
    function Descriptor($Side, [string[]]$Artifact) {
        Run-Node (@($Helper, 'descriptor', '--feed', $Feed, '--base-url', $baseUrl, '--identity', $Side.identity, '--publisher', $Side.publisher, '--version', $Side.version, '--descriptor-filename', 'update.appinstaller') + $Artifact)
    }
    $descriptor = Join-Path $Feed 'update.appinstaller'
    Descriptor $m.old @('--artifact-url', $m.old.artifact.url)
    try {
        # Bounded: a stalled CDN range must reach the fallback, not hold the leg until its timeout.
        $job = Start-Job -ScriptBlock { param($d) $ErrorActionPreference = 'Stop'; Add-AppxPackage -AppInstallerFile $d } -ArgumentList $descriptor
        try {
            if (-not (Wait-Job $job -Timeout 1200)) { throw 'Add-AppxPackage from the CDN did not finish within 20 min' }
            Receive-Job $job -ErrorAction Stop | Out-Null
        } finally { Remove-Job $job -Force }
    } catch {
        # A CDN/Delivery Optimization failure must not fail the leg: fall back to the proven local
        # feed with the pinned bytes. Anything else (a wrong package) fails the same way again.
        Write-Host "::warning::OLD install streamed from the CDN failed ($($_.Exception.Message)); retrying from a verified local copy"
        if (Get-AppxPackage -Name $m.old.identity) { throw 'A partial OLD install is present; refusing to retry over it' }
        Wait-Download (Start-Download 'old') $m.old 30
        Descriptor $m.old @('--bundle', 'old.msixbundle')
        Add-AppxPackage -AppInstallerFile $descriptor
    }
    $installed = $true
    $old = Installed $m.old
    # Captured now: once App Installer removes the OLD package, its AppxPackage object reads an empty InstallLocation.
    $oldInstallLocation = [string]$old.package.InstallLocation
    # Pin a real OS-registered update source before launching the application.
    $old.package | Select-Object Name, Version, Publisher, Architecture, InstallLocation | ConvertTo-Json | Set-Content (Join-Path $Proof 'old-package.json')
    $marker = Join-Path $env:HERMES_HOME 'bundle-state-marker'
    $witness = [Guid]::NewGuid().ToString()
    Set-Content -LiteralPath $marker -Value $witness
    $python = (Get-Command python.exe).Source
    $verifier = Join-Path $Assets 'verify-plugin-preservation.py'
    & $python $verifier seed --home $env:HERMES_HOME --external (Join-Path $Work 'external-plugin')
    if ($LASTEXITCODE -ne 0) { throw 'Plugin seed failed' }
    & $python $verifier snapshot --home $env:HERMES_HOME --out (Join-Path $Work 'plugins-before.json')
    if ($LASTEXITCODE -ne 0) { throw 'Plugin snapshot failed' }
    if ($EarlyStart) {
        # OLD is installed and seeded; everything from here needs NEW. Launching OLD only now keeps
        # its lifetime (and the chat mock's) what it is on a leg that starts after the build.
        $waitStart = Get-Date
        # Wait while the Windows builds and transitions-win32 still run, until this job's clock
        # leaves the leg (healthy: x64 ~12, arm64 ~20 min after NEW) its NewLegReserveSeconds.
        if (-not $env:LEG_JOB_DEADLINE) { throw 'An early-started leg needs LEG_JOB_DEADLINE' }
        $awaitDeadline = [int64]$env:LEG_JOB_DEADLINE - $NewLegReserveSeconds
        Run-Node @($Helper, 'await-manifest', '--manifest-url', $ManifestUrl, '--arch', $Arch, '--old', $OldPinPath, '--check', $env:BUNDLE_AWAIT_CHECK, '--deadline', "$awaitDeadline", '--out', $ManifestPath)
        Write-Host "  [early start] NEW manifest pinned after $([int]((Get-Date) - $waitStart).TotalMinutes) min of waiting for $($env:BUNDLE_AWAIT_CHECK)"
        $PinPath = $ManifestPath
        $m = Get-Content -Raw -LiteralPath $ManifestPath | ConvertFrom-Json
        # NEW downloads now, while OLD launches and chats; it is published after that chat (below).
        $newDownload = Start-Download 'new'
    }
    $mock = Start-DesktopJourneyMock $Node $Assets $Work $env:HERMES_HOME $Proof
    # OLD launches against a feed that still names OLD. Windows asks App Installer to check the
    # feed on a package's first launch (the install does not count as a check), and App Installer
    # 1.30 answers an update it finds there with its own blocking "Update Hermes Agent?" prompt,
    # so OLD's window never opened (release A/B, x64 runner). NEW is published after OLD's chat,
    # as a user with the app open meets a release; the UIA driver presses About's "Check for
    # updates", then the app's own update action.
    # NEW keeps downloading (started at the top, or on an early start since its pin above)
    # while OLD launches and chats.
    # Keep Playwright's actual OLD window alive across chat and the native UIA trigger.
    $oldChatReady = Join-Path $Proof 'old-chat-ready.json'
    $oldDriver = Start-Process -FilePath $Node -ArgumentList @(
        ('"' + (Join-Path $Assets 'drive-update.cjs') + '"'), ('"' + $old.exe + '"'),
        ('"' + $Proof + '"'), $m.old.commit, '--native-handoff'
    ) -PassThru -RedirectStandardOutput (Join-Path $Proof 'old-chat-driver.log') -RedirectStandardError (Join-Path $Proof 'old-chat-driver-error.log')
    # Start-Process returns a process with no open handle; once it exits, ExitCode reads as $null.
    $null = $oldDriver.Handle
    $deadline = (Get-Date).AddMinutes(6)
    while (-not (Test-Path -LiteralPath $oldChatReady)) {
        if ($oldDriver.HasExited -or (Get-Date) -ge $deadline) { throw 'Mandatory OLD desktop chat failed before the update trigger' }
        Start-Sleep -Milliseconds 200
    }
    $ready = Get-Content -LiteralPath $oldChatReady -Raw | ConvertFrom-Json
    $oldRows = Main-Processes $old.exe
    if ($oldRows.Count -ne 1 -or $oldRows[0].ProcessId -ne $ready.pid -or $ready.exe -cne $old.exe -or $ready.oldSha -cne $m.old.commit) {
        throw 'OLD chat did not run in the identified installed app process'
    }
    $oldChat = Get-Content -LiteralPath (Join-Path $Proof 'desktop-chat-old.json') -Raw | ConvertFrom-Json
    if ($oldChat.status -ne 'passed') { throw 'Mandatory OLD chat receipt failed' }
    $oldProcess = $oldRows[0]
    $oldProcess | Select-Object ProcessId, CreationDate, ExecutablePath | ConvertTo-Json | Set-Content (Join-Path $Proof 'old-process.json')
    # NEW is published only now, after OLD's chat (see above).
    Wait-Download $newDownload $m.new 30
    Descriptor $m.new @('--bundle', 'new.msixbundle')
    # Fresh evidence only: an earlier attempt's waiter log must not classify this one.
    $waiterLog = Join-Path $env:TEMP 'hermes-relaunch-waiter.log'
    if (Test-Path -LiteralPath $waiterLog) { Move-Item -LiteralPath $waiterLog -Destination "$waiterLog.before-update" -Force }
    Remove-Item -LiteralPath (Join-Path $Work 'known-failure.json'), (Join-Path $Work 'known-failure-state.json') -Force -ErrorAction SilentlyContinue
    Publish-SandboxEnv
    $clickStart = Get-Date
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Assets 'windows-bundled-drive-update.ps1') -OldProcessId $oldProcess.ProcessId -ProofDir $Proof -ResultPath (Join-Path $Proof 'click.json')
    if ($LASTEXITCODE -ne 0) { throw 'Real in-app update trigger failed' }
    $click = Get-Content -Raw (Join-Path $Proof 'click.json') | ConvertFrom-Json
    if (-not $click.ok -or -not $click.exited) { throw 'In-app trigger receipt is not successful' }
    if (-not $oldDriver.WaitForExit(30000) -or $oldDriver.ExitCode -ne 0) { throw 'OLD Playwright ownership did not release after native process close' }
    # Healthy legs relaunch NEW 1.5 (x64) to 4 (arm64) minutes after the trigger.
    $deadline = (Get-Date).AddMinutes(10)
    $new = $null; $newRows = @()
    do {
        $pkg = Get-AppxPackage -Name $m.new.identity
        if ($pkg -and $pkg.Version.ToString() -ceq $m.new.version) {
            $new = Installed $m.new
            $newRows = Main-Processes $new.exe
            if ($newRows.Count -eq 1) { break }
        }
        Start-Sleep -Seconds 2
    } while ((Get-Date) -lt $deadline)
    $knownFailure = $null
    if (-not $new -or $newRows.Count -ne 1) {
        $relaunchFailure = 'Native update did not automatically relaunch the new package'
        # Classified only when NEW is the installed package and no Hermes runs at all.
        if (-not $new -or $newRows.Count -ne 0) { throw $relaunchFailure }
        $knownFailure = Get-KnownRelaunchFailure $relaunchFailure $m.old $m.new $oldProcess.ProcessId $clickStart $oldInstallLocation
        if (-not $knownFailure) { throw $relaunchFailure }
        $new = Installed $m.new
        $newRows = Open-FromStart $m.new $new
    }
    $newProcess = $newRows[0]
    if ($newProcess.CreationDate -le $oldProcess.CreationDate) { throw 'New process was not created after OLD' }
    & (Join-Path $Assets 'windows-stale-processes.ps1') -OldInstallLocation $oldInstallLocation -ProofDir $Proof
    $healthy = $false
    $deadline = (Get-Date).AddMinutes(3)
    do {
        $payloadRoot = Join-Path $new.package.InstallLocation 'app\resources\agent-payload'
        $payloadProcesses = @(Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith($payloadRoot + '\', [StringComparison]::OrdinalIgnoreCase) })
        foreach ($proc in $payloadProcesses) {
            foreach ($connection in @(Get-NetTCPConnection -State Listen -OwningProcess $proc.ProcessId -ErrorAction SilentlyContinue)) {
                try {
                    $response = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:$($connection.LocalPort)/api/health" -TimeoutSec 2
                    if ($response.StatusCode -eq 200) { $healthy=$true; $healthyPid=$proc.ProcessId; $response.Content | Set-Content (Join-Path $Proof 'backend-health.json'); break }
                } catch { }
            }
            if ($healthy) { break }
        }
        if (-not $healthy) { Start-Sleep -Seconds 2 }
    } while (-not $healthy -and (Get-Date) -lt $deadline)
    if (-not $healthy) { throw 'New packaged backend never returned HTTP 200 health' }
    # NEW must run on this leg's sandbox, not the runner user's default home (a Start launch drops
    # this process's environment). Positive proof only: NEW's Desktop rewrites its sandbox marker in
    # userData on every Windows boot, and the gateway that answered health logs its own pid to
    # logs/gateway-exit-diag.log under the HERMES_HOME it resolved when it starts.
    $userDataMarker = Join-Path $env:HERMES_DESKTOP_USER_DATA_DIR 'windows-sandbox-fallback.json'
    $gatewayDiag = Join-Path $env:HERMES_HOME 'logs\gateway-exit-diag.log'
    $markerFresh = $false; $gatewayStart = $null
    $deadline = (Get-Date).AddSeconds(60)
    do {
        $markerFresh = (Test-Path -LiteralPath $userDataMarker) -and (Get-Item -LiteralPath $userDataMarker).LastWriteTime -ge $newProcess.CreationDate
        $gatewayStart = Get-Content -LiteralPath $gatewayDiag -ErrorAction SilentlyContinue | ForEach-Object { try { $_ | ConvertFrom-Json } catch { } } |
            Where-Object { $_.tag -eq 'gateway.start' -and $_.pid -eq $healthyPid -and [datetime]$_.ts -ge $newProcess.CreationDate } | Select-Object -Last 1
        if ($markerFresh -and $gatewayStart) { break }
        Start-Sleep -Seconds 2
    } while ((Get-Date) -lt $deadline)
    if (-not $markerFresh) { throw "NEW Desktop (pid $($newProcess.ProcessId)) did not boot on the sandbox user data: $userDataMarker was not written after $($newProcess.CreationDate.ToString('o'))" }
    if (-not $gatewayStart) { throw "Healthy backend pid $healthyPid did not resolve the sandbox HERMES_HOME: no gateway.start record for it in $gatewayDiag" }
    Write-Host "  [sandbox] NEW resolved the sandbox: $userDataMarker written $((Get-Item -LiteralPath $userDataMarker).LastWriteTime.ToString('o')); healthy backend pid $healthyPid started at $($gatewayStart.ts) per $gatewayDiag"
    & $python $verifier verify --home $env:HERMES_HOME --snapshot (Join-Path $Work 'plugins-before.json') --report (Join-Path $Proof 'plugin-preservation.json')
    if ($LASTEXITCODE -ne 0) { throw 'Plugin preservation failed' }
    if ((Get-Content -Raw $marker).Trim() -cne $witness) { throw 'User-state witness changed' }
    # Record automatic relaunch before ANY driver-owned NEW launch.
    $automaticRelaunch = -not $knownFailure
    $knownId = if ($knownFailure) { [string]$knownFailure.id } else { $null }
    @{ oldPid=$oldProcess.ProcessId; oldBirth=$oldProcess.CreationDate; newPid=$newProcess.ProcessId; newBirth=$newProcess.CreationDate; newPath=$newProcess.ExecutablePath; automaticRelaunch=$automaticRelaunch; openedFromStart=(-not $automaticRelaunch); knownFailure=$knownId } |
        ConvertTo-Json -Depth 8 | Set-Content (Join-Path $Proof 'relaunch-proof.json')
    Close-VerifiedDesktop $new.exe $newProcess.ProcessId
    @{ phase='new'; launch='post-update-launch'; automaticRelaunchProof='relaunch-proof.json' } |
        ConvertTo-Json | Set-Content (Join-Path $Proof 'desktop-chat-new-launch.json')
    Run-Node @((Join-Path $Assets 'desktop-smoke.ts'), '--exe', $new.exe, '--root', $payloadRoot, '--origin', 'bundled',
        '--home', $env:HERMES_HOME, '--user-data', $env:HERMES_DESKTOP_USER_DATA_DIR, '--out', $Proof,
        '--phase', 'new', '--expect-commit', $m.new.commit, '--mock-url', $env:HERMES_E2E_MOCK_URL)
    @{ ok=$true; oldVersion=$m.old.version; newVersion=$m.new.version; oldPid=$oldProcess.ProcessId; oldBirth=$oldProcess.CreationDate; newPid=$newProcess.ProcessId; newBirth=$newProcess.CreationDate; newPath=$newProcess.ExecutablePath; stamp=$new.stamp; automaticRelaunch=$automaticRelaunch; knownFailure=$knownId } | ConvertTo-Json -Depth 8 | Set-Content (Join-Path $Proof 'acceptance.json')
    if ($knownFailure) {
        # A known leg passes only after every check above ran on the user-opened NEW. It is
        # reported as `known [n]`, never a plain pass: the receipt goes to the job's output (the
        # workflow uploads it as install-e2e-known-<id>--<leg>) and the job summary.
        Copy-Item -LiteralPath (Join-Path $Work 'known-failure.json') -Destination (Join-Path $Proof 'known-failure.json') -Force
        Write-Host "::notice title=Known historical failure::$($knownFailure.title). Hermes was opened from Start; NEW $($m.new.version) started, chatted and kept the user's data."
        if ($env:GITHUB_OUTPUT) { Add-Content -LiteralPath $env:GITHUB_OUTPUT -Value "known_failure=$($knownFailure.id)" -Encoding UTF8 }
        if ($env:GITHUB_STEP_SUMMARY) {
            Add-Content -LiteralPath $env:GITHUB_STEP_SUMMARY -Encoding UTF8 -Value @(
                '| combination | start |', '|---|---|',
                "| ``windows: packaged-app -> open-app-update`` | known [^1] ($($m.old.tag) -> $($m.new.tag), $Arch) |", '',
                "[^1]: **$($knownFailure.title).** $($knownFailure.explanation) [Evidence]($($knownFailure.evidence)).")
        }
    }
    $passed = $true
} finally {
    if (-not $passed) {
        # Before teardown removes the package; a collection error must not replace the leg's own.
        $oldLoc = if ($old) { $oldInstallLocation } else { '' }
        try { & (Join-Path $Assets 'windows-update-evidence.ps1') -OutDir (Join-Path $Proof 'update-evidence') -Since $LegStart -Identity $m.old.identity -OldInstallLocation $oldLoc }
        catch { Write-Host "  [evidence] collection failed: $($_.Exception.Message)" }
    }
    if ($newDownload -and -not $newDownload.process.HasExited) { Stop-Process -Id $newDownload.process.Id -ErrorAction SilentlyContinue }
    if ($mock -and -not $mock.HasExited) { Stop-Process -Id $mock.Id -ErrorAction SilentlyContinue }
    if ($oldDriver -and -not $oldDriver.HasExited) { Stop-Process -Id $oldDriver.Id -ErrorAction SilentlyContinue }
    if (-not $server.HasExited) { Stop-Process -Id $server.Id -ErrorAction SilentlyContinue }
    if ($PriorUserEnv) {
        try { Restore-UserEnv } catch { Write-Host "::warning::could not restore HKCU\Environment: $($_.Exception.Message)" }
    }
    if ($loopbackExempted) {
        # A teardown error must not replace the leg's own or skip the package removal below.
        try { & (Join-Path $Assets 'windows-appinstaller-loopback.ps1') -Action Remove }
        catch { Write-Host "::warning::$($_.Exception.Message)" }
    }
    # Disposable runner teardown only, scoped to the package installed by this leg.
    if ($installed) {
        $pkg = Get-AppxPackage -Name $m.old.identity
        if ($pkg) {
            Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith($pkg.InstallLocation + '\', [StringComparison]::OrdinalIgnoreCase) } | ForEach-Object { Stop-Process -Id $_.ProcessId -ErrorAction SilentlyContinue }
            Remove-AppxPackage -Package $pkg.PackageFullName
        }
    }
}
