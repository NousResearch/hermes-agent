"""The Windows Startup-folder login item: the small ``.vbs`` in the user's Startup folder that runs
``<home>\\gateway-service\\<task>.vbs`` at logon when ``schtasks`` refused to register the task.

That launcher waits for the gateway and quits with its exit code. A gateway asks to be started again
by exiting 75 (``GATEWAY_SERVICE_RESTART_EXIT_CODE``: the loop-liveness watchdog, a lost host lock,
a dependency or runtime change), and systemd, s6 and launchd all relaunch it. The Startup folder has
no supervisor, so the chainer itself is the one: it waits for the launcher and runs it again on 75
(#156780), under three rules:

* **Rolling cap.** At most :data:`RESTARTS_PER_HOUR` relaunches in any 3600 s, recorded in
  ``<task>.relaunches`` beside the launcher (UTC unix seconds, pruned and rewritten under a
  ``CreateFolder`` mutex), so a logon, a reboot or a second chainer draws on the same budget. Past
  it the chainer quits with 75 rather than loop.
* **A stop wins.** ``hermes gateway stop`` bumps ``<task>.relaunch-generation``
  (:func:`cancel_pending_relaunches`). The chainer reads it before each launch and gives up when it
  changed, including during the pause after a 75, when there is no gateway PID for stop to drain.
* **An update owns the install.** An update pauses a gateway through the same exit 75 and starts
  it again itself after the swap. Before every launch, the first one at logon included, the chainer
  judges the ``.hermes-update-in-progress`` marker with the updater's own rule (contract C1, as
  ``update_lock.judge_marker``): a live owner or delegate (creation time within 2 s, or a claim
  without one younger than 20 min) or an empty claim younger than 5 s holds it off; a dead or
  malformed claim does not. At logon it waits for the update to finish and then launches; after a
  75 it leaves the gateway to the update.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
from collections.abc import Callable
from pathlib import Path

#: Relaunches the chainer grants an exit 75 within any rolling hour before it gives up.
RESTARTS_PER_HOUR = 5
#: Pause before each relaunch, so a gateway that exits 75 at once does not spin.
RESTART_DELAY_MS = 15_000
#: How long a logon waits for a live update before leaving the start to it (marker.ps1's release wait).
UPDATE_WAIT_SECONDS = 7200
#: Marker poll interval while a logon waits for an update.
UPDATE_POLL_MS = 2_000


def update_marker_for(target: str | Path) -> str:
    """The ``.hermes-update-in-progress`` marker an update of the home *target* belongs to writes:
    ``update_lock.update_marker_path`` of that home, i.e. its profile-tree ROOT
    (``get_default_hermes_root``, which also follows a linked profile home back to its root).
    *target* sits in ``<home>\\gateway-service``."""
    from hermes_cli.update_lock import MARKER_NAME
    from hermes_constants import get_default_hermes_root

    home = os.path.dirname(os.path.dirname(str(target)))
    return str(get_default_hermes_root(home=home) / MARKER_NAME)


def generation_path(script_path: Path) -> Path:
    return script_path.with_suffix(".relaunch-generation")


def cancel_pending_relaunches(script_path: Path) -> None:
    """Bump the stop generation a running chainer compares before each launch. Best effort: a stop
    never fails over its supervisor's bookkeeping."""
    path = generation_path(script_path)
    try:
        current = int(path.read_text(encoding="ascii").strip() or 0)
    except (OSError, ValueError):
        current = 0
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(f"{current + 1}\r\n", encoding="ascii")
        os.replace(tmp, path)
    except OSError as exc:
        with contextlib.suppress(OSError):
            tmp.unlink()
        print(f"⚠ Could not cancel the login item's pending gateway relaunch: {exc}")


# The marker judge, the rolling cap and a UTC clock (VBScript has none; WMI does). VBScript has no
# Val either, and CDbl reads the locale's decimal separator, so Num parses the dotted numbers.
_FUNCTIONS = r"""
Function Num(s)
  Dim t, sign, dot
  t = Trim(s)
  sign = 1
  If Left(t, 1) = "-" Then sign = -1
  If Left(t, 1) = "-" Or Left(t, 1) = "+" Then t = Mid(t, 2)
  dot = InStr(t, ".")
  Num = 0
  If dot = 0 Then
    If digitRe.Test(t) Then Num = CDbl(t)
  Else
    If digitRe.Test(Left(t, dot - 1)) Then Num = CDbl(Left(t, dot - 1))
    If digitRe.Test(Mid(t, dot + 1)) Then Num = Num + CDbl(Mid(t, dot + 1)) / (10 ^ Len(Mid(t, dot + 1)))
  End If
  Num = sign * Num
End Function

Function UnixNow()
  Dim t
  UnixNow = DateDiff("s", #1/1/1970#, Now)
  For Each t In wmi.ExecQuery("Select * From Win32_UTCTime")
    UnixNow = DateDiff("s", #1/1/1970#, DateSerial(t.Year, t.Month, t.Day) + TimeSerial(t.Hour, t.Minute, t.Second))
  Next
End Function

Function WmiTimeToUnix(s)
  ' yyyymmddHHMMSS.ffffff+UUU: local time, UTC offset in minutes
  WmiTimeToUnix = DateDiff("s", #1/1/1970#, DateSerial(CInt(Mid(s, 1, 4)), CInt(Mid(s, 5, 2)), CInt(Mid(s, 7, 2))) _
    + TimeSerial(CInt(Mid(s, 9, 2)), CInt(Mid(s, 11, 2)), CInt(Mid(s, 13, 2)))) + Num(Mid(s, 15, 7)) - Num(Mid(s, 22)) * 60
End Function

Function Digits(s, maxLen)
  ' ASCII digits (leading zeros allowed) of at most maxLen significant digits, else -1
  Dim t
  Digits = -1
  If Not digitRe.Test(s) Then Exit Function
  t = s
  Do While Len(t) > 1 And Left(t, 1) = "0"
    t = Mid(t, 2)
  Loop
  If Len(t) > maxLen Then Exit Function
  Digits = CDbl(t)
End Function

Function IdentityLive(pid, ct, started)
  Dim p, created
  IdentityLive = False
  If pid <= 0 Or pid > 4294967295 Then Exit Function
  For Each p In wmi.ExecQuery("Select CreationDate From Win32_Process Where ProcessId=" & CStr(pid))
    created = p.CreationDate
    If ct = "" Or IsNull(created) Then
      IdentityLive = (UnixNow() - started) <= 1200
    Else
      IdentityLive = Abs(WmiTimeToUnix(created) - Num(ct)) <= 2
    End If
  Next
End Function

Function UpdateRunning()
  ' Contract C1 as update_lock.judge_marker reads it: a live owner or delegate is a running update.
  Dim f, text, lines, i, pid, started, ct, dpid, dct, ms
  UpdateRunning = False
  If Not fso.FileExists(marker) Then Exit Function
  On Error Resume Next
  Set f = fso.GetFile(marker)
  If f.Size = 0 Then
    UpdateRunning = DateDiff("s", f.DateLastModified, Now) < 5
    Exit Function
  End If
  text = fso.OpenTextFile(marker, 1).ReadAll
  If Err.Number <> 0 Then
    UpdateRunning = fso.FileExists(marker)  ' held by its writer: busy, not dead
    Exit Function
  End If
  On Error GoTo 0
  If Left(text, 3) = Chr(239) & Chr(187) & Chr(191) Then text = Mid(text, 4)
  lines = Split(text, vbLf)
  For i = 0 To UBound(lines)
    If Right(lines(i), 1) = vbCr Then lines(i) = Left(lines(i), Len(lines(i)) - 1)
    lines(i) = trimRe.Replace(lines(i), "")
  Next
  If UBound(lines) < 1 Then Exit Function
  pid = Digits(lines(0), 10)
  started = Digits(lines(1), 20)
  If pid < 0 Or started < 0 Then Exit Function  ' malformed: dead
  ct = ""
  If UBound(lines) >= 2 Then
    If ctRe.Test(lines(2)) Then ct = Mid(lines(2), 4)
  End If
  dpid = 0
  For i = 3 To UBound(lines)
    If dpid <= 0 And delegateRe.Test(lines(i)) Then
      Set ms = delegateRe.Execute(lines(i))
      dpid = Digits(ms.Item(0).SubMatches(0), 10)
      dct = ms.Item(0).SubMatches(1)
    End If
  Next
  UpdateRunning = IdentityLive(pid, ct, started)
  If Not UpdateRunning And dpid > 0 Then UpdateRunning = IdentityLive(dpid, dct, started)
End Function

Function Generation()
  Generation = ""
  On Error Resume Next
  If fso.FileExists(generationFile) Then Generation = Trim(fso.OpenTextFile(generationFile, 1).ReadLine)
End Function

Function TakeLock()
  ' CreateFolder fails while another chainer holds it; one older than 60 s was left by a dead holder.
  Dim i
  TakeLock = False
  On Error Resume Next
  For i = 1 To 200
    Err.Clear
    fso.CreateFolder lockDir
    If Err.Number = 0 Then
      TakeLock = True
      Exit Function
    End If
    Err.Clear
    If DateDiff("s", fso.GetFolder(lockDir).DateCreated, Now) > 60 Then fso.DeleteFolder lockDir, True
    WScript.Sleep 50
  Next
End Function

Function GrantRelaunch(expected)
  ' The rolling cap every chainer of this launcher shares: prune to the last hour, record now.
  ' Rechecked under the lock (taking it can wait): a stop, an update or an uninstall meanwhile
  ' cancels the relaunch before it is recorded.
  Dim nowS, kept, count, line, f, tmp
  GrantRelaunch = False
  If Not TakeLock() Then Exit Function
  If Generation() <> expected Or UpdateRunning() Or Not fso.FileExists(target) Then
    fso.DeleteFolder lockDir, True
    Exit Function
  End If
  On Error Resume Next
  nowS = UnixNow()
  kept = ""
  count = 0
  If fso.FileExists(relaunchFile) Then
    Set f = fso.OpenTextFile(relaunchFile, 1)
    Do Until f.AtEndOfStream
      line = Trim(f.ReadLine)
      If digitRe.Test(line) Then
        If nowS - CDbl(line) < 3600 Then
          kept = kept & line & vbCrLf
          count = count + 1
        End If
      End If
    Loop
    f.Close
  End If
  If count < RESTARTS_PER_HOUR Then
    kept = kept & CStr(nowS) & vbCrLf
    GrantRelaunch = True
  End If
  Err.Clear
  tmp = relaunchFile & ".tmp"
  Set f = fso.CreateTextFile(tmp, True)
  f.Write kept
  f.Close
  If Err.Number = 0 Then
    If fso.FileExists(relaunchFile) Then fso.DeleteFile relaunchFile, True
    fso.MoveFile tmp, relaunchFile
  End If
  If Err.Number <> 0 Then GrantRelaunch = False  ' an unrecorded relaunch would escape the cap
  fso.DeleteFolder lockDir, True
End Function
"""


def build_startup_launcher(script_path: Path, description: str, quote: Callable[[str], str]) -> str:
    """The Startup-folder ``.vbs`` (CRLF-terminated). Quits silently if the target is gone so a
    stale entry doesn't error on every login."""
    from gateway.restart import GATEWAY_SERVICE_RESTART_EXIT_CODE

    target = str(script_path.with_suffix(".vbs"))
    command = subprocess.list2cmdline(["wscript.exe", target])
    head = [
        f"' {description}",
        "Option Explicit",
        "Dim fso, sh, wmi, digitRe, trimRe, ctRe, delegateRe",
        "Dim target, marker, generationFile, relaunchFile, lockDir, code, gen, waited",
        f"Const RESTARTS_PER_HOUR = {RESTARTS_PER_HOUR}",
        f"target = {quote(target)}",
        f"marker = {quote(update_marker_for(target))}",
        f"generationFile = {quote(str(generation_path(script_path)))}",
        f"relaunchFile = {quote(str(script_path.with_suffix('.relaunches')))}",
        f"lockDir = {quote(str(script_path.with_suffix('.relaunch-lock')))}",
        'Set fso = CreateObject("Scripting.FileSystemObject")',
        "If Not fso.FileExists(target) Then WScript.Quit 0",
        'Set sh = CreateObject("WScript.Shell")',
        'Set wmi = GetObject("winmgmts:\\\\.\\root\\cimv2")',
        'Set digitRe = New RegExp : digitRe.Pattern = "^[0-9]+$"',
        'Set trimRe = New RegExp : trimRe.Pattern = "^[ \\t]+|[ \\t]+$" : trimRe.Global = True',
        'Set ctRe = New RegExp : ctRe.Pattern = "^ct:[0-9]+(\\.[0-9]+)?$"',
        'Set delegateRe = New RegExp : delegateRe.Pattern = "^delegate:([0-9]+) ct:([0-9]+(?:\\.[0-9]+)?)$"',
    ]
    body = [
        # A logon during an update waits for it (a stop or an uninstall ends the wait).
        "gen = Generation()",
        "waited = 0",
        "Do While UpdateRunning()",
        f"  If waited >= {UPDATE_WAIT_SECONDS * 1000} Then WScript.Quit 0",
        f"  WScript.Sleep {UPDATE_POLL_MS}",
        f"  waited = waited + {UPDATE_POLL_MS}",
        "  If Generation() <> gen Or Not fso.FileExists(target) Then WScript.Quit 0",
        "Loop",
        "Do",
        "  gen = Generation()",
        # Window style 0, bWaitOnReturn True: the launcher quits with the gateway's (mapped) code.
        f"  code = sh.Run({quote(command)}, 0, True)",
        f"  If code <> {GATEWAY_SERVICE_RESTART_EXIT_CODE} Then Exit Do",
        f"  WScript.Sleep {RESTART_DELAY_MS}",
        # A stop since this launch, an update (it relaunches after the swap), a removed install.
        "  If Generation() <> gen Or UpdateRunning() Or Not fso.FileExists(target) Then Exit Do",
        # Only a relaunch that will happen spends the budget (a cancelled one must not).
        "  If Not GrantRelaunch(gen) Then Exit Do",
        "Loop",
        "WScript.Quit code",
    ]
    return "\r\n".join(head + body + [""] + _FUNCTIONS.strip("\n").split("\n")) + "\r\n"
