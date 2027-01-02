/**
 * windows-process-scan.ts
 *
 * Asynchronous Windows process enumeration and tree-kill helpers so PowerShell
 * (`Get-CimInstance Win32_Process`) and `taskkill /T /F` never block Electron's
 * main event loop during uninstall lock-release, orphan reaping, or app quit.
 *
 * Dependency-free from Electron so every branch (single-object vs array JSON
 * normalization, malformed output, non-Windows no-ops, error propagation, and
 * single-flight re-entrancy coalescing) can be unit-tested directly.
 */

import { execFile, type ExecFileOptionsWithStringEncoding } from 'node:child_process'
import { promisify } from 'node:util'

import { listWindowsProcesses, type RunningProcess } from './package-process-reap'
import { hiddenWindowsChildOptions } from './windows-child-options'

const execFilePromisified = promisify(execFile)

export const WINDOWS_PROCESS_SCAN_TIMEOUT_MS = 15_000
export const WINDOWS_PROCESS_SCAN_MAX_BUFFER = 16 * 1024 * 1024

const WINDOWS_PROCESS_SCAN_SCRIPT =
  'Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -and $_.CommandLine } | Select-Object ProcessId, ExecutablePath, CommandLine | ConvertTo-Json -Compress'

export interface WindowsProcessExecOptions {
  encoding?: BufferEncoding
  maxBuffer?: number
  timeout?: number
  windowsHide?: boolean
}

export interface WindowsProcessExecResult {
  stdout: string
  stderr?: string
}

export type WindowsProcessExecFile = (
  file: string,
  args: readonly string[],
  options: WindowsProcessExecOptions
) => Promise<WindowsProcessExecResult>

export interface WindowsProcessScanEntry {
  ProcessId?: unknown
  ExecutablePath?: string
  CommandLine?: string
}

export interface WindowsProcessExecDeps {
  execFileAsync?: WindowsProcessExecFile
  isWindows?: boolean
}

async function defaultExecFileAsync(
  file: string,
  args: readonly string[],
  options: WindowsProcessExecOptions
): Promise<WindowsProcessExecResult> {
  const execOptions: ExecFileOptionsWithStringEncoding = {
    encoding: options.encoding ?? 'utf8',
    ...(options.maxBuffer !== undefined ? { maxBuffer: options.maxBuffer } : {}),
    ...(options.timeout !== undefined ? { timeout: options.timeout } : {}),
    ...(options.windowsHide !== undefined ? { windowsHide: options.windowsHide } : {})
  }

  const pending = execFilePromisified(file, args, execOptions)
  pending.child.stdin?.end()
  const { stdout, stderr } = await pending

  return { stdout, stderr }
}

function isProcessRecord(value: unknown): value is WindowsProcessScanEntry {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

/**
 * Parse PowerShell `ConvertTo-Json -Compress` output into a process entry array.
 *
 * PowerShell emits a bare JSON object when exactly one process matches, an array
 * when multiple match, and empty output when none match. Empty, primitive, null,
 * or malformed payloads normalize safely to `[]`.
 */
export function parseWindowsProcessScanJson(stdout: string): WindowsProcessScanEntry[] {
  const trimmed = String(stdout ?? '').trim()

  if (!trimmed) {
    return []
  }

  let parsed: unknown

  try {
    parsed = JSON.parse(trimmed)
  } catch {
    return []
  }

  if (Array.isArray(parsed)) {
    return parsed.filter(isProcessRecord)
  }

  return isProcessRecord(parsed) ? [parsed] : []
}

/**
 * Enumerate Windows processes with readable executable paths and command lines
 * asynchronously without blocking the Electron main loop.
 */
export async function scanWindowsProcessesAsync(
  deps: WindowsProcessExecDeps = {}
): Promise<WindowsProcessScanEntry[]> {
  const isWindows = deps.isWindows ?? process.platform === 'win32'

  if (!isWindows) {
    return []
  }

  const runExecFile = deps.execFileAsync ?? defaultExecFileAsync
  const options = hiddenWindowsChildOptions(
    {
      encoding: 'utf8',
      maxBuffer: WINDOWS_PROCESS_SCAN_MAX_BUFFER,
      timeout: WINDOWS_PROCESS_SCAN_TIMEOUT_MS
    },
    isWindows
  )

  const { stdout } = await runExecFile(
    'powershell',
    ['-NoProfile', '-NonInteractive', '-Command', WINDOWS_PROCESS_SCAN_SCRIPT],
    options
  )

  return parseWindowsProcessScanJson(stdout)
}

/**
 * Force-kill the entire Windows process tree rooted at `pid` asynchronously via
 * `taskkill /PID <pid> /T /F`.
 *
 * The command is deliberately not widened: one owned PID, `/T /F`, nothing else.
 * Failures propagate untouched so close/stop and orphan-reap callers never
 * discard taskkill errors.
 */
export async function forceKillProcessTreeAsync(pid: number, deps: WindowsProcessExecDeps = {}): Promise<void> {
  const isWindows = deps.isWindows ?? process.platform === 'win32'

  if (!isWindows) {
    return
  }

  if (!Number.isInteger(pid) || pid <= 0) {
    return
  }

  const runExecFile = deps.execFileAsync ?? defaultExecFileAsync
  const options = hiddenWindowsChildOptions({}, isWindows)

  await runExecFile('taskkill', ['/PID', String(pid), '/T', '/F'], options)
}

/**
 * Run async tree-kills for Windows close/stop and return a synchronous
 * `killTree` adapter that replays every captured failure into
 * `finishWindowsCloseStop`.
 *
 * Every kill finishes before `finishWindowsCloseStop` inventories surviving PIDs
 * or clears locks, and every taskkill failure is preserved verbatim.
 */
export async function prepareWindowsCloseStopKills(
  ownedPids: readonly number[],
  deps: WindowsProcessExecDeps = {}
): Promise<(pid: number) => void> {
  const isWindows = deps.isWindows ?? process.platform === 'win32'

  if (!isWindows) {
    return (): void => undefined
  }

  const pids = ownedPids.filter(pid => Number.isInteger(pid) && pid > 0)
  const outcomesByPid = new Map<number, Array<{ error?: unknown; failed: boolean }>>()

  for (const pid of pids) {
    const queue = outcomesByPid.get(pid) ?? []

    try {
      await forceKillProcessTreeAsync(pid, { ...deps, isWindows })
      queue.push({ failed: false })
    } catch (error) {
      queue.push({ error, failed: true })
    }

    outcomesByPid.set(pid, queue)
  }

  return (pid: number): void => {
    const outcome = outcomesByPid.get(pid)?.shift()

    if (outcome?.failed) {
      throw outcome.error
    }
  }
}

/**
 * Asynchronous counterpart to `package-process-reap.ts`'s `listWindowsProcesses`.
 * Reuses the exact PowerShell command spec and line parser from
 * `package-process-reap.ts` while moving execution off the Electron main loop.
 */
export async function listWindowsProcessesAsync(deps: WindowsProcessExecDeps = {}): Promise<RunningProcess[]> {
  const isWindows = deps.isWindows ?? process.platform === 'win32'

  if (!isWindows) {
    return []
  }

  let capturedFile = ''
  let capturedArgs: string[] = []
  let capturedTimeout = 0
  let capturedWindowsHide = true

  listWindowsProcesses((file, args, options) => {
    capturedFile = file
    capturedArgs = args
    capturedTimeout = options.timeout
    capturedWindowsHide = options.windowsHide

    return ''
  })

  if (!capturedFile) {
    return []
  }

  const runExecFile = deps.execFileAsync ?? defaultExecFileAsync
  const options = hiddenWindowsChildOptions(
    {
      encoding: 'utf8',
      maxBuffer: WINDOWS_PROCESS_SCAN_MAX_BUFFER,
      timeout: capturedTimeout,
      windowsHide: capturedWindowsHide
    },
    isWindows
  )

  const { stdout } = await runExecFile(capturedFile, capturedArgs, options)

  return listWindowsProcesses(() => stdout)
}

export interface SingleFlightSweep {
  /**
   * Starts a new sweep if none is currently running. Returns `true` when a sweep
   * was started, or `false` when an earlier sweep is still in flight.
   */
  trigger: () => boolean
  /** True while a sweep invocation has not yet settled. */
  isInFlight: () => boolean
  /** Returns the active sweep promise while in flight, or `null` when idle. */
  current: () => Promise<void> | null
}

/**
 * Re-entrancy guard for periodic best-effort async sweeps (such as the 300 ms
 * release-gate poll): ensures at most one PowerShell scan runs at a time and
 * always releases the guard on resolve or reject so subsequent passes can retry.
 */
export function createSingleFlightSweep(
  run: () => Promise<void>,
  onError?: (error: unknown) => void
): SingleFlightSweep {
  let inFlight: Promise<void> | null = null

  return {
    trigger(): boolean {
      if (inFlight !== null) {
        return false
      }

      const pending = Promise.resolve()
        .then(run)
        .catch(error => {
          onError?.(error)
        })
        .finally(() => {
          if (inFlight === pending) {
            inFlight = null
          }
        })

      inFlight = pending

      return true
    },
    isInFlight(): boolean {
      return inFlight !== null
    },
    current(): Promise<void> | null {
      return inFlight
    }
  }
}
