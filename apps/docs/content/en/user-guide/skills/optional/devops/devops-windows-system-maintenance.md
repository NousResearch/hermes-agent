---
title: "Windows System Maintenance — Diagnose and fix Windows issues: disk, services, OneDrive"
sidebar_label: "Windows System Maintenance"
description: "Diagnose and fix Windows issues: disk, services, OneDrive"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Windows System Maintenance

Diagnose and fix Windows issues: disk, services, OneDrive.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/devops/windows-system-maintenance` |
| Path | `optional-skills/devops/windows-system-maintenance` |
| Version | `1.0.0` |
| Author | 123mikeyd |
| License | MIT |
| Platforms | windows |
| Tags | `windows`, `system-administration`, `disk-cleanup`, `troubleshooting`, `onedrive` |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Windows System Maintenance

Perform Windows system administration from the Hermes git-bash terminal: disk
cleanup, disabling unwanted services, managing startup, resetting folder
redirections, and read-only triage of crashes, black screens, microphone
failures, and sluggish desktops. It emphasizes evidence over guessing, and
never changes system state without the user's approval.

## When to Use

- "Drive full" / low free space, or a request to clean up old downloads.
- A reported crash, black screen, freeze, or unresponsive dialog.
- A microphone that no app can hear.
- Preparing to restart/shut down with unsaved work open.
- Separating local folders from OneDrive sync while preserving cloud copies.

## Prerequisites

- The `terminal` tool runs through git-bash (MSYS), not PowerShell or cmd.exe.
  Use POSIX shell syntax; invoke PowerShell explicitly.
- PowerShell commands: `powershell.exe -NoProfile -Command "..."`.
- Registry operations: `reg add`, `reg query`, `reg delete` (native in git-bash).

## Procedure

### Disk Space Investigation

1. Check overall disk: `df -h /c`.
2. Top-level directory sizes (`du -sh` on the usual suspects). Run individually
   if a combined call times out — model/asset dirs can take minutes.
3. Drill into the biggest: `du -sh ~/SomeDir/* | sort -rh | head -15`.
4. Find large files: `search_files` (target='files') then `du` per candidate.
5. Nominate duplicates by name+size only, then compare full relative-path
   inventories and SHA-256 before deleting anything.

### Urgent local-drive cleanup

1. Record exact starting free bytes (`shutil.disk_usage('C:/').free`).
2. Inventory package caches, browser caches, shader caches, crash dumps, and
   installer staging. Inspect ownership and contents before deletion — a folder
   named `cache` or `Temp` is not automatically disposable.
3. Prefer owner-aware cleanup (`uv cache clean`); for inspected pip/npm caches,
   target the cache payload only, never venvs or installed packages.
4. Re-measure free bytes after each batch; report net observed gain separately
   from logical bytes deleted.

### Black screens, crashes, and incident tracking

Acknowledge the report before starting read-only checks: boot state, display
devices, resources, event logs. Separate user reports from verified
observations; an empty crash log is an evidence gap, not a rebuttal. For the
read-only diagnostic sequence and event-log interpretation, see
`references/black-screen-triage.md`.

### Microphone failures

Inspect settings directly before editing anything. Inventory endpoints, then
mic privacy gates (`HKCU:\Software\Microsoft\Windows\CurrentVersion\
CapabilityAccessManager\ConsentStore\microphone`), then the Recording panel.
Keep device presence, default input, privacy, mute/gain, and actual signal as
separate findings; require a live signal test before declaring it fixed.

### Closing unresponsive error dialogs

1. Identify the dialog: `Get-Process` for `Id`, `ProcessName`, `MainWindowTitle`;
   join to `Get-CimInstance Win32_Process` for `ExecutablePath`/`CommandLine`.
2. After authorization, revalidate the target PID+title, then call
   `CloseMainWindow()` first — do not kill every process sharing an engine name.
3. A dialog reborn under a new PID means a retrying parent; resolve the owner,
   not just the instance.

### Planned restart / shutdown

Inventory active workers and visible editors before pausing anything; request a
durable checkpoint from each owner. Save a restart handoff (resumable
artifacts, unfinished work, task ownership), and verify OS PID/child exit on
pause. Distinguish "prepared to restart" from an actual restart command.

## OneDrive: local-first separation

Default new working projects and large assets to verified local paths outside
sync roots; treat OneDrive as a separate, deliberate destination. Preserve each
folder (verified SHA-256 copy) BEFORE toggling backup off. For the full
per-folder sequence: `references/onedrive-separation.md`.

### Disabling OneDrive (historical commands — not a complete migration)

Only after preservation, and only for a specifically authorized repair:

```bash
taskkill /F /IM OneDrive.exe
taskkill /F /IM "OneDrive.Sync.Service.exe"
reg delete "HKCU\Software\Microsoft\Windows\CurrentVersion\Run" /v OneDrive /f
schtasks /Change /TN "\OneDrive Reporting Task-S-1-5-21-..." /DISABLE
schtasks /Change /TN "\OneDrive Standalone Update Task-S-1-5-21-..." /DISABLE
schtasks /Change /TN "\OneDrive Startup Task-S-1-5-21-..." /DISABLE
```

Find exact task names first: `schtasks /query /fo LIST 2>/dev/null | grep -i onedrive`.

## Pitfalls

- **git-bash `taskkill` syntax**: use single forward slashes `/F /IM`. git-bash
  auto-converts `//F` to a path and `taskkill` rejects it.
- Prune Windows reparse points (junctions) before traversal or deletion; with
  Python check `lstat().st_file_attributes & 0x400`.
- `du -sh` on huge model dirs may exceed the terminal timeout — run individual
  subdirs or in the background.
- OneDrive can be full in the cloud while small locally; inspect the account's
  actual quota, not the local folder size.
- A healthy device-manager status does not prove an app's graphics context
  works; a clean Defender scan does not rule out stolen cloud credentials.

## Verification

After each change, read it back and re-measure (free bytes, service state,
registry value, shell path). Report what was inspected separately from what was
changed; never present an untested remedy as a verified fix.
