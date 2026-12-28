/**
 * Non-blocking Electron main-process I/O and Windows process-probe helpers
 * extracted from `electron/main.ts` (#173868) to eliminate mid-session
 * event-loop stalls while keeping `main.ts` under its file-line cap.
 */

import * as childProcess from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'
import { promisify } from 'node:util'

import { ACTIVE_LOG_POLL_MS, reclaimActiveLogIfOversizedAsync } from './log-rotation'
import { isExternalVenvHolder, isHermesOwnedVenvDaemon } from './venv-holder-select'
import type { hiddenWindowsChildOptions } from './windows-child-options'

export interface WindowsProcessInfo {
  CommandLine?: string
  ExecutablePath?: string
  ProcessId?: unknown
}

export interface VenvHolderCleanupDeps {
  forceKillProcessTree: (pid: number) => void
  hiddenWindowsChildOptions: typeof hiddenWindowsChildOptions
  isWindows: boolean
  log: (line: string) => void
  resolveVenvDir: (updateRoot: string) => string
}

export async function scanWindowsProcessesAsync(
  hiddenOptions: typeof hiddenWindowsChildOptions
): Promise<WindowsProcessInfo[]> {
  if (typeof childProcess.execFile !== 'function') {
    return []
  }

  const execFileAsync = promisify(childProcess.execFile)
  const { stdout } = await execFileAsync(
    'powershell',
    [
      '-NoProfile',
      '-Command',
      'Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -and $_.CommandLine } | Select-Object ProcessId, ExecutablePath, CommandLine | ConvertTo-Json -Compress'
    ],
    hiddenOptions({ encoding: 'utf8', timeout: 15_000 })
  )

  const parsed = JSON.parse(String(stdout || '[]'))

  return Array.isArray(parsed) ? parsed : [parsed]
}

async function killMatchingVenvHoldersAsync(
  updateRoot: string,
  deps: VenvHolderCleanupDeps,
  predicate: (executablePath: string | undefined, commandLine: string | undefined, scriptsDir: string) => boolean,
  label: string
): Promise<void> {
  if (!deps.isWindows) {
    return
  }

  const scriptsDir = path.join(deps.resolveVenvDir(updateRoot), 'Scripts')
  let holders: WindowsProcessInfo[] = []

  try {
    holders = (await scanWindowsProcessesAsync(deps.hiddenWindowsChildOptions)).filter(p =>
      predicate(p?.ExecutablePath, p?.CommandLine, scriptsDir)
    )
  } catch {
    return
  }

  for (const holder of holders) {
    const pid = Number(holder?.ProcessId)

    if (!Number.isInteger(pid) || pid <= 0) {
      continue
    }

    deps.log(`[updates] stopping ${label} PID ${pid} before hand-off`)

    try {
      deps.forceKillProcessTree(pid)
    } catch (error) {
      deps.log(`[updates] taskkill PID ${pid} failed: ${error instanceof Error ? error.message : String(error)}`)
    }
  }
}

export function killHermesOwnedVenvDaemonsAsync(updateRoot: string, deps: VenvHolderCleanupDeps): Promise<void> {
  return killMatchingVenvHoldersAsync(
    updateRoot,
    deps,
    isHermesOwnedVenvDaemon,
    'Hermes-owned venv daemon (hindsight)'
  )
}

export function killExternalVenvHoldersAsync(updateRoot: string, deps: VenvHolderCleanupDeps): Promise<void> {
  return killMatchingVenvHoldersAsync(
    updateRoot,
    deps,
    isExternalVenvHolder,
    'external Hermes venv holder (autostart gateway/dashboard)'
  )
}

export function startAsyncChromiumLogWatcher(file: string, log: (line: string) => void): void {
  const io = {
    size: async (f: string) => {
      try {
        return (await fs.promises.stat(f)).size
      } catch {
        return null
      }
    },
    truncate: (f: string) => fs.promises.truncate(f, 0)
  }

  let inFlight = false

  const timer = setInterval(() => {
    if (inFlight) {
      return
    }

    inFlight = true
    void reclaimActiveLogIfOversizedAsync(file, io)
      .then(truncated => {
        if (truncated) {
          log(`[diagnostics] truncated oversized Chromium log ${file}`)
        }
      })
      .catch(() => {
        // Best-effort — an unbounded log beats a crashed shell.
      })
      .finally(() => {
        inFlight = false
      })
  }, ACTIVE_LOG_POLL_MS)

  timer.unref?.()
}

export async function readLatestSyncReceiptAsync(hermesHome: string): Promise<Record<string, unknown> | null> {
  const receiptPath = path.join(hermesHome, 'logs', 'update_receipts', 'latest.json')

  try {
    const text = await fs.promises.readFile(receiptPath, 'utf8')
    const stripped = text.charCodeAt(0) === 0xfeff ? text.slice(1) : text

    return JSON.parse(stripped)
  } catch {
    return null
  }
}
