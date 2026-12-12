// Opens the OS's own process manager from the System Resources panel, where the
// user can end or inspect what the panel's process lists point at. The panel
// itself stays read-only: killing belongs to the tool built for it.
//
// The renderer hides the button against a remote backend (the listed
// processes live on another machine), so this only ever opens a local tool.

import type { ChildProcess, SpawnOptions } from 'node:child_process'

export interface MonitorCommand {
  command: string
  args: string[]
}

// One candidate per platform except Linux, where the desktop environment decides
// which monitor exists; the first that spawns wins.
const MONITORS: Record<string, readonly MonitorCommand[]> = {
  darwin: [{ command: 'open', args: ['-a', 'Activity Monitor'] }],
  linux: [
    { command: 'gnome-system-monitor', args: [] },
    { command: 'plasma-systemmonitor', args: [] },
    { command: 'ksysguard', args: [] },
    { command: 'xfce4-taskmanager', args: [] },
    { command: 'mate-system-monitor', args: [] },
    { command: 'lxtask', args: [] }
  ],
  win32: [{ command: 'taskmgr.exe', args: [] }]
}

export function systemMonitorCandidates(platform: NodeJS.Platform): readonly MonitorCommand[] {
  return MONITORS[platform] ?? []
}

export type SpawnFn = (command: string, args: string[], options: SpawnOptions) => ChildProcess

export interface OpenSystemMonitorResult {
  ok: boolean
  error?: string
}

/** Spawn the first candidate that starts. A missing binary surfaces as the
 *  child's 'error' event (ENOENT), not a throw, so each attempt waits for
 *  either 'spawn' or 'error' before moving on. */
export async function openSystemMonitor(platform: NodeJS.Platform, spawn: SpawnFn): Promise<OpenSystemMonitorResult> {
  const candidates = systemMonitorCandidates(platform)

  if (!candidates.length) {
    return { ok: false, error: 'unsupported platform' }
  }

  let lastError = 'no system monitor found'

  for (const { command, args } of candidates) {
    const started = await new Promise<string | null>(resolve => {
      try {
        const child = spawn(command, args, { detached: true, stdio: 'ignore' })

        child.once('spawn', () => {
          child.unref()
          resolve(null)
        })
        child.once('error', error => resolve(error.message))
      } catch (error) {
        resolve(error instanceof Error ? error.message : String(error))
      }
    })

    if (started === null) {
      return { ok: true }
    }

    lastError = started
  }

  return { ok: false, error: lastError }
}

export function registerSystemMonitorIpc({
  ipcMain,
  platform,
  spawn
}: {
  ipcMain: { handle: (channel: string, listener: () => Promise<OpenSystemMonitorResult>) => void }
  platform: NodeJS.Platform
  spawn: SpawnFn
}): void {
  ipcMain.handle('hermes:system-monitor:open', () => openSystemMonitor(platform, spawn))
}
