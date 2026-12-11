# marker-claim.ps1 -- claim / delegate / release / heartbeat / helper ops of
# the update marker, dot-sourced by marker.ps1 (still before any Add-Type).
# Every function here mutates the marker only inside one Open-MarkerLock hold
# (A7 rule 1) and judges it inside that same hold.
#
# Claim modes (hand-off protocol 2, see windows.ps1):
#   -HandoffRun R   new Desktop: ADOPT ONLY its bridge (line 1 = the Desktop's
#                   live incarnation, run:R, no live delegate), else refuse.
#   -DesktopPid P   old packaged Desktop (no run): it spawned a cmd.exe
#                   wrapper (our parent) and then OVERWROTE the marker with a
#                   v1 "<wrapper pid>\n<startedAt>\n". Accepted by LINEAGE,
#                   never by dropping the check -- see Invoke-MarkerAdoptLegacy.
#   neither         plain claim: reclaim a dead/malformed marker, refuse a live one.

function Write-MarkerOwnClaim([bool]$Exists, [int64]$Started, $Run, [string]$Verb) {
    # Caller holds the lock. Our canonical claim, published or rewritten.
    if (-not $Run) { $Run = $script:ResultRunId }
    $runs = @("run:$Run")
    $body = Format-MarkerBody $PID $Started $script:MarkerOwnCtText $null $runs
    $ok = if ($Exists) { Set-MarkerBodyLocked $body } else { (Publish-MarkerNew $body) -eq 'published' }
    if (-not $ok) {
        Write-HandoffLog "could not write the update marker; refusing"
        return 'refused'
    }
    $script:StartedAt = $Started
    $script:MarkerLastHeartbeat = Get-Date
    return $Verb
}

function Get-MarkerKeptStartedAt($Info) {
    # One acquisition time for the whole chain: keep a sane line 2.
    if ($Info -and $Info.StartedAt -gt 0 -and $Info.StartedAt -le (Get-UnixNow)) { return [int64]$Info.StartedAt }
    return [int64]$script:StartedAt
}

function Invoke-MarkerAdoptRun($Read, [int]$Desktop, [string]$Run) {
    # Protocol 2 (SPEC 4a step 4): adopt-only of the Desktop bridge for run R.
    $info = $Read.Info
    $reason = $null
    if ($Desktop -le 0) { $reason = "-HandoffRun needs -DesktopPid" }
    elseif ($Run -cnotmatch $script:MarkerRunPattern) { $reason = "invalid run id" }
    elseif ($Read.State -eq 'absent') { $reason = "no bridge marker" }
    elseif ($null -eq $info) { $reason = "the marker is not a bridge claim" }
    elseif ($info.Pid -ne $Desktop) { $reason = "the marker names pid $($info.Pid)" }
    elseif ($info.Run -cne $Run) { $reason = "the marker carries run '$($info.Run)'" }
    elseif (-not (Test-ProcessIdentityExact $Desktop $info.Ct)) { $reason = "the bridge is not the desktop's live incarnation" }
    elseif ($Read.Judgement.DelegateState -in @('live', 'ours')) { $reason = "a delegate (pid $($info.DelegatePid)) is running" }
    if ($reason) {
        if ($Read.Judgement -and $Read.Judgement.Owner) { $script:MarkerBlocker = $Read.Judgement.Owner }
        Write-HandoffLog "update marker is not the bridge of desktop pid $Desktop for run ${Run}: $reason. The Desktop gave up on this hand-off; exiting without claiming"
        return 'refused'
    }
    $verdict = Write-MarkerOwnClaim $true (Get-MarkerKeptStartedAt $info) $Run 'adopted'
    if ($verdict -eq 'adopted') { Write-HandoffLog "adopted update marker from desktop pid $Desktop run $Run (pid $PID)" }
    return $verdict
}

# The launcher-lineage rule -- ONE rule, the same in marker.sh
# (marker_launcher_rule); the shared table is
# tests/scripts/desktop_update/lineage_rule_cases.py. An OLD Desktop's bridge
# "<launcher pid>\n<started_at>\n" (v1: no ct, no delegate) names the launcher
# it spawned (its cmd.exe wrapper) instead of itself. It is adopted iff it does
# not name the Desktop and
#   the named pid is alive: it is our parent AND (its parent is the Desktop OR
#                           line 2 == HERMES_UPDATE_STARTED_AT);
#   the named pid is gone:  line 2 == HERMES_UPDATE_STARTED_AT (`start /b`
#                           wrappers exit at once).
function Test-MarkerLauncherRule($Facts) {
    if (-not $Facts.V1 -or $Facts.NamesDesktop) { return $false }
    if ($Facts.NamedAlive) { return [bool]($Facts.NamedIsOurParent -and ($Facts.NamedParentIsDesktop -or $Facts.EnvStartedMatches)) }
    return [bool]$Facts.EnvStartedMatches
}

function Test-MarkerEnvStartedAt([string]$Line2) {
    # HERMES_UPDATE_STARTED_AT is plain ASCII digits (no sign, no spaces) of line 2's value.
    $e = [string]$env:HERMES_UPDATE_STARTED_AT
    if ($e -cnotmatch '\A[0-9]+\z' -or $Line2 -cnotmatch '\A[0-9]+\z') { return $false }
    $e = $e.TrimStart('0'); $want = $Line2.TrimStart('0')
    return $e -ceq $want
}

function Get-MarkerLineage([int]$Desktop, $Info) {
    # X = our recorded parent: the old Desktop's cmd.exe wrapper.
    $x = Get-ParentProcessId $PID
    $xAlive = $false
    $xParent = 0
    if ($x -gt 0) {
        $xAlive = (Get-LiveProcessCt $x).Alive
        if ($xAlive) { $xParent = Get-ParentProcessId $x }
    }
    $launcher = $false
    if ($Info) {
        $named = [int64]$Info.Pid
        $namedAlive = if ($named -eq $x) { $xAlive } else { $named -gt 0 -and (Get-LiveProcessCt $named).Alive }
        $facts = @{
            V1 = ($null -eq $Info.Ct -and $Info.DelegatePid -le 0); NamesDesktop = ($named -eq $Desktop)
            NamedAlive = $namedAlive; NamedIsOurParent = ($x -gt 0 -and $named -eq $x)
            NamedParentIsDesktop = ($namedAlive -and $named -eq $x -and $xParent -eq $Desktop)
            EnvStartedMatches = (Test-MarkerEnvStartedAt $Info.StartedAtText)
        }
        $launcher = Test-MarkerLauncherRule $facts
    }
    return @{
        Parent = $x; ParentAlive = $xAlive; Grandparent = $xParent; LauncherClaim = $launcher
        Ancestor = ($x -gt 0 -and ($x -eq $Desktop -or ($xAlive -and $xParent -eq $Desktop)))
    }
}

function Invoke-MarkerAdoptLegacy($Read, [int]$Desktop) {
    # SPEC 4c: an OLD packaged Desktop (no run id) + this script.
    $info = $Read.Info
    $j = $Read.Judgement
    $lineage = Get-MarkerLineage $Desktop $info
    if ($lineage.LauncherClaim) {
        $verdict = Write-MarkerOwnClaim $true (Get-MarkerKeptStartedAt $info) $null 'adopted'
        if ($verdict -eq 'adopted') { Write-HandoffLog "adopted update marker from desktop pid $Desktop's launcher pid $($lineage.Parent) (pid $PID)" }
        return $verdict
    }
    if ($info -and $info.Pid -eq $Desktop -and $j.OwnerState -eq 'live' -and $j.DelegateState -notin @('live', 'ours')) {
        $verdict = Write-MarkerOwnClaim $true (Get-MarkerKeptStartedAt $info) $null 'adopted'
        if ($verdict -eq 'adopted') { Write-HandoffLog "adopted update marker from desktop pid $Desktop (pid $PID)" }
        return $verdict
    }
    if ($j.Verdict -in @('absent', 'dead', 'malformed') -and $lineage.Ancestor) {
        if ($Read.State -ne 'absent') { Write-HandoffLog "reclaiming stale update marker (owner pid $(if ($info) { $info.Pid } else { '?' }) is not running)" }
        $verdict = Write-MarkerOwnClaim ($Read.State -ne 'absent') $script:StartedAt $null 'claimed'
        if ($verdict -eq 'claimed') { Write-HandoffLog "claimed update marker (pid $PID) for desktop pid $Desktop" }
        return $verdict
    }
    if ($j.Owner) { $script:MarkerBlocker = $j.Owner }
    $named = if ($info) { "pid $($info.Pid)" } else { $j.Verdict }
    Write-HandoffLog "update marker ($named) is neither the live bridge of desktop pid $Desktop nor its launcher's (parent pid $($lineage.Parent)): it gave up on this hand-off; exiting without claiming"
    return 'refused'
}

function Invoke-MarkerClaim {
    # The FIRST act of windows.ps1. Returns claimed | adopted | refused.
    # Keep adopt-only HandoffRun separate: old Desktop / direct launches also
    # need a stable result identity, but must retain their legacy claim rules.
    $script:ResultRunId = if ($HandoffRun) { $HandoffRun } else { [Guid]::NewGuid().ToString("N") }
    $epoch = Get-UnixNow
    $startedAt = 0L
    $hasStartedAt = [int64]::TryParse($env:HERMES_UPDATE_STARTED_AT, [ref]$startedAt)
    if (-not $hasStartedAt -or $startedAt -gt $epoch -or ($epoch - $startedAt) -gt $script:MarkerCeilingSeconds) {
        $startedAt = $epoch
    }
    $script:StartedAt = $startedAt
    $ctx = New-MarkerContext
    if ($null -ne $ctx.OwnCt) { $script:MarkerOwnCtText = Format-Ct $ctx.OwnCt }
    $lock = Open-MarkerLock
    if ($null -eq $lock) {
        Write-HandoffLog "update marker lock ($MarkerPath.lock) stayed busy; refusing"
        return 'refused'
    }
    try {
        $read = Read-MarkerLocked $ctx
        if ($read.State -eq 'busy') {
            Write-HandoffLog "update marker is being written by another process; refusing"
            return 'refused'
        }
        if ($HandoffRun) { return Invoke-MarkerAdoptRun $read $DesktopPid $HandoffRun }
        if ($DesktopPid -gt 0) { return Invoke-MarkerAdoptLegacy $read $DesktopPid }
        $j = $read.Judgement
        if ($j.Verdict -eq 'live') {
            $script:MarkerBlocker = $j.Owner
            Write-HandoffLog "update marker is held by live pid $($j.Owner); refusing"
            return 'refused'
        }
        if ($read.State -ne 'absent') {
            $stalePid = if ($read.Info) { $read.Info.Pid } else { "?" }
            Write-HandoffLog "reclaiming stale update marker (owner pid $stalePid is not running)"
        }
        $verdict = Write-MarkerOwnClaim ($read.State -ne 'absent') $script:StartedAt $null 'claimed'
        if ($verdict -eq 'claimed') { Write-HandoffLog "claimed update marker (pid $PID)" }
        return $verdict
    } finally {
        $lock.Dispose()
    }
}

function Add-MarkerDelegate([int[]]$Candidates, [Diagnostics.Process]$StartedProcess) {
    # Name a running updater process (the `hermes update` child BEFORE it is
    # resumed, or a member of a tree that could not be quiesced) as the
    # delegate so every reader keeps the marker LIVE exactly as long as that
    # process lives. Only while line 1 is still our exact incarnation.
    # Returns published | kept (another live delegate stays) | skipped | lost.
    if ($script:MarkerClaim -notin @('claimed', 'adopted')) { return 'lost' }
    $lock = Open-MarkerLock
    if ($null -eq $lock) { Write-HandoffLog "update marker lock stayed busy; could not name a delegate"; return 'lost' }
    try {
        $ctx = New-MarkerContext
        $read = Read-MarkerLocked $ctx
        $info = $read.Info
        if ($null -eq $info -or $read.Judgement.OwnerState -ne 'ours') {
            Write-HandoffLog "update marker no longer names this hand-off (pid $PID); not naming a delegate"
            return 'lost'
        }
        # A delegate this hand-off saw exit is not running, whatever wears its pid now.
        if ($read.Judgement.DelegateState -eq 'live' -and $info.DelegatePid -notin @($Candidates) -and
            -not (Test-MarkerDelegateExited $info $script:MarkerExitedDelegate)) {
            Write-HandoffLog "update marker keeps its running delegate pid $($info.DelegatePid)"
            return 'kept'
        }
        foreach ($candidate in @($Candidates)) {
            if ($candidate -le 0 -or $candidate -eq $PID) { continue }
            if ($StartedProcess -and $candidate -eq $StartedProcess.Id) {
                # StartAssigned pins a handle before returning the suspended child. Its
                # identity is already known even if a process-table query cannot see it.
                # A handle read that throws falls back to the pid probe, so a failure
                # still ends in 'skipped' and the caller terminates the suspended child.
                $ct = try {
                    if ($StartedProcess.HasExited) { $null } else { ConvertTo-UnixCt $StartedProcess.StartTime }
                } catch { (Get-LiveProcessCt $candidate -Fresh).Ct }
                if ($null -eq $ct) { continue }
            } else {
                $probe = Get-LiveProcessCt $candidate -Fresh
                if (-not $probe.Alive -or $null -eq $probe.Ct) { continue }
                $ct = $probe.Ct
            }
            $ctText = Format-Ct $ct
            $line = "delegate:$candidate ct:$ctText"
            if (-not (Set-MarkerBodyLocked (Format-MarkerBody $info.Pid $info.StartedAtText $info.CtText $line $info.Runs))) { return 'lost' }
            $script:MarkerDelegate = @{ Pid = [int64]$candidate; CtText = $ctText }
            Write-HandoffLog "update marker now names updater pid $candidate as its delegate"
            return 'published'
        }
        return 'skipped'
    } finally {
        $lock.Dispose()
    }
}

function Complete-MarkerDelegate([int]$ProcessId) {
    # The caller watched the delegate it published exit, through its own handle
    # to that process. From here on the pid is free for any other process
    # (Windows hands a freed pid to the next one within a second), and one that
    # was created within the tolerance of the recorded creation time, or is gone
    # before its own can be read, reads live. So this hand-off never judges that
    # identity by pid again: not in its release, not when it names a new delegate.
    if ($script:MarkerDelegate -and $script:MarkerDelegate.Pid -eq $ProcessId) { $script:MarkerExitedDelegate = $script:MarkerDelegate }
}

function Test-MarkerDelegateExited($Info, $Exited) {
    # Does the delegate line name exactly the identity (pid + recorded ct) $Exited?
    return [bool]($Info -and $Exited -and $Info.DelegatePid -eq $Exited.Pid -and $Info.DelegateCtText -ceq $Exited.CtText)
}

function Invoke-MarkerRelease($ExitedDelegate = $script:MarkerExitedDelegate) {
    # Corpus 'release' under the lock: owner deletes, or hands the claim over
    # to a live delegate; anything that is not ours is kept. $ExitedDelegate
    # (@{ Pid; CtText }) is a delegate the caller already saw exit: probed by
    # pid again here, a process that reused that pid could read live and be
    # handed the marker. The hand-off's own is the update step it watched exit
    # (Complete-MarkerDelegate); the custodian passes the one it waited on.
    if ($NoMarkerCleanup -or $script:MarkerClaim -notin @('claimed', 'adopted')) { Stop-MarkerCustodian; return }
    # R6: never while a survivor of the update still holds the checkout lock --
    # the marker would read free while that process still mutates the checkout.
    # Line 2 keeps its heartbeat through that wait: an old packaged Desktop would
    # otherwise age-delete the marker 20 minutes into it.
    $waited = 0
    while (Test-CheckoutLockHeld) {
        if ($waited -eq 0) { Write-HandoffLog "a process still holds the checkout update lock; keeping the update marker until it exits" }
        $script:MarkerReleaseWaited = $true
        if ($waited -ge $script:MarkerReleaseWaitSeconds) {
            Write-HandoffLog "checkout update lock still held after $($waited)s; leaving the update marker"
            Stop-MarkerCustodian
            return
        }
        Update-MarkerHeartbeat
        Start-Sleep -Seconds 1
        $waited++
    }
    # The custodian (line 1) is stopped only once the release is done: until
    # then an old Desktop must keep reading a live owner.
    $lock = Open-MarkerLock
    if ($null -eq $lock) { Stop-MarkerCustodian; Write-HandoffLog "update marker lock stayed busy; leaving the marker to identity-checking readers"; return }
    try {
        if (-not [System.IO.File]::Exists($MarkerPath)) { return }
        $info = ConvertFrom-MarkerText (Read-MarkerText)
        if (Test-MarkerDelegateExited $info $ExitedDelegate) { $info.DelegatePid = 0 }
        $release = Get-MarkerReleaseAction $info (New-MarkerContext)
        switch ($release.Action) {
            'delete' { if (Remove-MarkerLocked) { Write-HandoffLog "removed update marker (owned)" } }
            'rewrite' {
                if (Set-MarkerBodyLocked $release.Text) {
                    Write-HandoffLog "handed update marker over to running pid $((ConvertFrom-MarkerText $release.Text).Pid)"
                }
            }
            default {
                $owner = if ($info) { $info.Pid } else { '?' }
                Write-HandoffLog "leaving update marker: owned by pid '$owner', not us ($PID)"
            }
        }
    } catch {
        Write-HandoffLog "could not release the update marker: $($_.Exception.Message)"
    } finally {
        $lock.Dispose()
        Stop-MarkerCustodian
    }
}

function Update-MarkerHeartbeat {
    # Old packaged Electron readers age a marker on line 2 (20-minute
    # ceiling, then delete it). While a step runs, refresh line 2 every 5
    # minutes -- only while line 1 is still our exact incarnation.
    if ($script:MarkerClaim -notin @('claimed', 'adopted')) { return }
    $now = Get-Date
    if ($script:MarkerLastHeartbeat -and ($now - $script:MarkerLastHeartbeat).TotalSeconds -lt $script:MarkerHeartbeatSeconds) { return }
    $script:MarkerLastHeartbeat = $now
    $lock = Open-MarkerLock 500
    if ($null -eq $lock) { return }
    try {
        $ctx = New-MarkerContext
        $read = Read-MarkerLocked $ctx
        if ($null -eq $read.Info -or $read.Judgement.OwnerState -ne 'ours') { return }
        $info = $read.Info
        [void](Set-MarkerBodyLocked (Format-MarkerBody $info.Pid $ctx.Now $info.CtText (Get-MarkerDelegateLine $info) $info.Runs))
    } catch {} finally {
        $lock.Dispose()
    }
}

function Start-MarkerCustodian {
    # An old packaged Desktop judges the marker by lines 1 and 2 alone (never
    # the delegate or the marker lock), and we can be killed outright
    # (taskkill /F runs no finally) while the resumed `hermes update` or a
    # completion survivor still mutates the checkout. A takeover after our
    # death would leave an instant in which line 1 names a dead pid. So, before
    # any update work starts, a hidden watcher process that outlives us is
    # named on line 1 and the claim becomes "ours" as that watcher
    # ($script:MarkerOwner). If we die it keeps the marker until that work is
    # gone (Invoke-MarkerCustody); Invoke-MarkerRelease stops it once our own
    # release is done.
    if ($script:MarkerClaim -notin @('claimed', 'adopted')) { return }
    $exe = [Diagnostics.Process]::GetCurrentProcess().MainModule.FileName
    # A trailing backslash would escape the closing quote (CommandLineToArgvW).
    $arguments = "-NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$(Join-Path $PSScriptRoot 'windows.ps1')`" " +
        "-MarkerOp custody -InstallRoot `"$($InstallRoot.TrimEnd('\'))`" -CustodyOf $PID"
    try {
        $script:MarkerCustodian = Start-Process -FilePath $exe -ArgumentList $arguments -WindowStyle Hidden -PassThru -ErrorAction Stop
    } catch {
        Write-HandoffLog "could not start the update marker custodian: $($_.Exception.Message)"
        return
    }
    $custodian = $script:MarkerCustodian.Id
    $probe = Get-LiveProcessCt $custodian -Fresh
    $lock = if ($probe.Alive -and $null -ne $probe.Ct) { Open-MarkerLock } else { $null }
    if ($null -eq $lock) { Write-HandoffLog "could not name the update marker custodian; it takes over only if this hand-off dies"; return }
    try {
        $ctx = New-MarkerContext
        $read = Read-MarkerLocked $ctx
        $info = $read.Info
        if ($null -ne $info -and $read.Judgement.OwnerState -eq 'ours' -and
            (Set-MarkerBodyLocked (Format-MarkerBody $custodian $ctx.Now (Format-Ct $probe.Ct) (Get-MarkerDelegateLine $info) $info.Runs))) {
            $script:MarkerOwner = @{ Pid = $custodian; Ct = $probe.Ct }
            Write-HandoffLog "update marker names its custodian pid $custodian (hand-off pid $PID)"
        }
    } finally {
        $lock.Dispose()
    }
}

function Stop-MarkerCustodian {
    if ($null -eq $script:MarkerCustodian) { return }
    try { $script:MarkerCustodian.Kill() } catch {}   # it already exited
    $script:MarkerCustodian = $null
}

function Invoke-MarkerCustody([int]$Of) {
    # -MarkerOp custody: once hand-off pid $Of is gone, keep its claim -- which
    # names this process on line 1 since before the update work started
    # (Start-MarkerCustodian) -- and line 2 young while its delegate runs or the
    # checkout lock is held (bounded like the R6 wait), then release. Had that
    # handover failed, take the claim over now. A claim the hand-off released
    # or handed on is no longer its own: nothing to keep. Only the hand-off
    # ever wrote a delegate, so an unlocked look is enough to decide.
    $watched = Get-Process -Id $Of -ErrorAction SilentlyContinue
    if ($watched) { $watched.WaitForExit() }
    $info = ConvertFrom-MarkerText (Read-MarkerText)
    if ($null -eq $info -or $info.Pid -notin @($Of, $PID)) { return }
    $delegate = Get-MarkerDelegateLine $info
    # Line 1 naming our own live pid is us: judge it by the creation time the
    # hand-off recorded for us, not one re-derived another way.
    if ($info.Pid -eq $PID) { $script:MarkerOwner = @{ Pid = $PID; Ct = $info.Ct } }
    if ($info.Pid -eq $Of) {
        if (-not $delegate -and -not (Test-CheckoutLockHeld)) { return }
        $lock = Open-MarkerLock
        if ($null -eq $lock) { return }
        try {
            $ctx = New-MarkerContext
            $read = Read-MarkerLocked $ctx
            $info = $read.Info
            if ($null -eq $info -or $info.Pid -ne $Of -or (Test-ProcessIdentityLive $Of $info.Ct)) { return }
            $delegate = if ($read.Judgement.DelegateState -eq 'live') { Get-MarkerDelegateLine $info } else { $null }
            if (-not $delegate -and -not (Test-CheckoutLockHeld)) { return }
            if (-not (Set-MarkerBodyLocked (Format-MarkerBody $PID $ctx.Now (Format-Ct $ctx.OwnCt) $delegate $info.Runs))) { return }
        } finally {
            $lock.Dispose()
        }
    }
    # The delegate is held by a handle from here on, not looked up by pid:
    # Windows hands a freed pid to the next process within a second. Looked up
    # by pid, a stranger that took it kept the marker live for as long as it
    # ran (the cached creation time still matched), or, gone before its own
    # creation time could be read, was judged live by the release, which then
    # handed the marker over to the delegate that had already exited.
    $pin = if ($delegate) { Open-ProcessPin $info.DelegatePid $info.DelegateCt } else { @{ State = 'gone'; Process = $null } }
    $script:MarkerClaim = 'claimed'
    Write-HandoffLog "update hand-off pid $Of is gone; pid $PID keeps the update marker while its update holds the checkout"
    try {
        for ($waited = 0; ($delegate -and (Test-PinnedDelegateRunning $pin $info)) -or (Test-CheckoutLockHeld); $waited++) {
            if ($waited -ge $script:MarkerReleaseWaitSeconds) { return }
            Update-MarkerHeartbeat
            Start-Sleep -Seconds 1
        }
        # Past the wait the delegate was seen exited (or gone before the pin):
        # the release must not judge its pid again.
        $exited = if ($delegate) { @{ Pid = $info.DelegatePid; CtText = $info.DelegateCtText } } else { $null }
        Invoke-MarkerRelease $exited
    } finally {
        if ($pin.Process) { $pin.Process.Dispose() }
    }
}

function Test-PinnedDelegateRunning($Pin, $Info) {
    switch ($Pin.State) {
        'pinned' { return -not $Pin.Process.HasExited }
        'unpinned' { return Test-ProcessIdentityLive $Info.DelegatePid $Info.DelegateCt }
        default { return $false }
    }
}

function Invoke-MarkerOp([string]$Op, [int]$Desktop, [string]$Run) {
    # SPEC 6 helper ops (Electron's only way to mutate). Returns the verdict
    # line: absent | reclaimed | held | live <pid> | busy | withdrawn | taken <pid> | foreign.
    $lock = Open-MarkerLock
    if ($null -eq $lock) { return 'busy' }
    try {
        $ctx = New-MarkerContext
        $read = Read-MarkerLocked $ctx
        if ($read.State -eq 'absent') {
            # No marker is not proof nothing runs: an update can hold the checkout
            # lock before it publishes, or after it retires, its marker (R6).
            if ($Op -eq 'reclaim' -and (Test-CheckoutLockHeld)) { return 'held' }
            return 'absent'
        }
        if ($read.State -eq 'busy') { return 'busy' }
        $info = $read.Info
        $j = $read.Judgement
        if ($Op -eq 'reclaim') {
            if ($j.Verdict -in @('live', 'ours')) { return "live $($j.Owner)" }
            if (Test-CheckoutLockHeld) { return 'held' }   # R6: a survivor still mutates the checkout
            if (-not (Remove-MarkerLocked)) { return 'busy' }
            Write-HandoffLog "marker-op reclaim: removed a $($j.Verdict) update marker"
            return 'reclaimed'
        }
        # withdraw
        if ($null -eq $info -or $info.Run -cne $Run) { return 'foreign' }
        if ($info.Pid -eq $Desktop -and (Test-ProcessIdentityExact $Desktop $info.Ct)) {
            if (-not (Remove-MarkerLocked)) { return 'busy' }
            Write-HandoffLog "marker-op withdraw: removed the bridge of desktop pid $Desktop run $Run"
            return 'withdrawn'
        }
        if ($info.Pid -ne $Desktop -and $info.Pid -ne $PID -and (Test-ProcessIdentityExact $info.Pid $info.Ct)) {
            return "taken $($info.Pid)"
        }
        return 'foreign'
    } finally {
        $lock.Dispose()
    }
}

function Invoke-MarkerOpCli([string]$Op, [int]$Desktop, [string]$Run) {
    # Exactly one verdict line on stdout; 0 when one was printed, 64 on bad usage.
    if ($Op -cnotin @('reclaim', 'withdraw')) {
        [Console]::Error.WriteLine("unknown -MarkerOp '$Op' (reclaim|withdraw)")
        return 64
    }
    if ($Op -eq 'withdraw' -and ($Desktop -le 0 -or $Run -cnotmatch $script:MarkerRunPattern)) {
        [Console]::Error.WriteLine("-MarkerOp withdraw needs -DesktopPid and a valid -HandoffRun")
        return 64
    }
    [Console]::Out.WriteLine((Invoke-MarkerOp $Op $Desktop $Run))
    return 0
}
