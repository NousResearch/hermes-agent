# Read-only Windows black-screen triage

## 1. Establish state and symptom

Run PowerShell explicitly from git-bash. Single-quote the outer `-Command`
argument to keep bash from expanding PowerShell `$variables`.

```bash
powershell.exe -NoProfile -Command 'Get-CimInstance Win32_ComputerSystem | Select-Object BootupState; Get-CimInstance Win32_OperatingSystem | Select-Object Caption,LastBootUpTime,FreePhysicalMemory,TotalVisibleMemorySize; Get-CimInstance Win32_VideoController | Select-Object Name,Status,ConfigManagerErrorCode,DriverVersion,CurrentHorizontalResolution,CurrentVerticalResolution'
```

Use boot evidence rather than appearance to answer Safe Mode questions. Device
status OK describes the current device state, not historical stability.

Ask whether input/audio survived, whether all monitors were affected, whether
the monitor said "no signal", and whether failure occurred during play or on
exit.

## 2. Correlate event logs

Query a bounded time range around the incident:

- System: event 41, 6008, 1074; Display, nvlddmkm, WHEA and BugCheck
  providers; event 1001.
- Application: errors/hangs and the suspected executable.
- `Win32_ReliabilityRecords`: recent hardware/application failures.

For event 41 inspect the XML EventData fields with
`([xml]$event.ToXml()).Event.EventData.Data`, including BugcheckCode,
PowerButtonTimestamp, LongPowerButtonPressDetected, and WHEABootErrorCount.

Do not infer that zero BugcheckCode excludes a hard hang, nor that event 41
proves power-supply failure. Empty filtered results mean no matching records in
that window, not that the component did not fail.

Match event IDs together with ProviderName: IDs 1000–1002 are reused by
unrelated providers. If Message is blank, inspect
`([xml]$event.ToXml()).Event.EventData.Data` before classifying.

## 3. Check application activity without reading private content

Use `Get-Process` for IDs, CPU, working set, start time, and Responding. CPU is
cumulative: sample two readings separated by a short interval to assess current
activity. Responding=True does not establish that an Electron window renders.

For a capture/overlay client (Discord, OBS, etc.), inspect only technical logs
under `%APPDATA%\<app>\logs` — hook/capture logs and system-helper logs — never
message data, tokens, or account identifiers. A hook attach shows the overlay
attached to a game process; it does not prove the overlay caused a crash.

Interpretation:

| Evidence | Supported conclusion | Not established |
|---|---|---|
| Hook attach to a game process | Overlay attached to that game | Overlay caused the incident |
| Capture using shared textures | Graphics-capture interaction active | Frames saved/transmitted |
| Swapchain released / hook disconnected | Capture connection ended | App crash or driver failure |

## Live samples for sluggishness without a crash

```bash
powershell.exe -NoProfile -Command 'Get-Counter -Counter "\Processor(_Total)\% Processor Time","\Processor(_Total)\% DPC Time","\Processor(_Total)\% Interrupt Time","\Memory\Pages Input/sec","\PhysicalDisk(_Total)\Avg. Disk sec/Transfer","\System\Processor Queue Length" -SampleInterval 1 -MaxSamples 5 | ForEach-Object {$_.CounterSamples | Select-Object Path,CookedValue} | ConvertTo-Json'
```

Counter names are localized; inspect available counter sets if the English
paths do not resolve. Low aggregate CPU does not rule out short single-thread
stalls. Report the sample window, not a claim of continuous health.

## 4. Post-crash work-recovery audit

1. Retrieve the owning session's actual last commands and results; inspect only
   its project folder and identified outputs — do not relaunch the app to
   discover what survived.
2. Validate each candidate independently, catching errors per file. For PNGs
   use Pillow `Image.open(path).verify()`; parse JSON with `json.loads`.
   Existence and nonzero length are insufficient after an unclean shutdown.
3. If a project copy is unreadable, check the app's native output folder.
   Preserve damaged files; recovery writes a separate verified copy.
4. For suspected duplicate app instances, inspect `Get-CimInstance Win32_Process`
   for PID/parent/creation/command line; correlate listeners with
   `Get-NetTCPConnection -State Listen`.

## 5. Security concerns and follow-up

`Get-MpComputerStatus` reports antivirus state and signature age;
`Get-MpThreatDetection` filters by time. These do not rule out compromise or
assess provider-side API-key theft. For repeat incidents, compare exact onset,
app action, versions, capture/overlay activity, and recovery method against the
baseline, and record confirmed findings without guessing the root cause.
