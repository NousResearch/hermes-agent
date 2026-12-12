import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { resolveMacAppBundle } from './mac-bundle-location'
import { parseSingletonLockPid } from './singleton-lock'

export interface MacLockOwnerProbe {
  userDataDir: string
  hostname?: string
  selfPid?: number
  readLink?: (file: string) => string
  isAlive?: (pid: number) => boolean
  readExecutable?: (pid: number) => string | null
}

function pidIsAlive(pid: number): boolean {
  try {
    process.kill(pid, 0)

    return true
  } catch (error) {
    return (error as NodeJS.ErrnoException)?.code === 'EPERM'
  }
}

function readMacProcessExecutable(pid: number): string | null {
  try {
    // Non-TTY `comm=` is the full executable path; `-ww` keeps it untruncated everywhere.
    const out = execFileSync('/bin/ps', ['-ww', '-p', String(pid), '-o', 'comm='], {
      encoding: 'utf8',
      timeout: 2_000,
      stdio: ['ignore', 'pipe', 'ignore']
    })

    return out.trim() || null
  } catch {
    return null
  }
}

/**
 * The `.app` bundle of the LIVE process that holds `<userData>/SingletonLock`
 * (`<hostname>-<pid>` symlink), or null when there is no lock, it belongs to
 * another host, this process, or a dead PID. Read-only: never removes the lock.
 */
export function readMacLiveLockOwnerBundle(probe: MacLockOwnerProbe): string | null {
  let target: string

  try {
    target = (probe.readLink ?? fs.readlinkSync)(path.join(probe.userDataDir, 'SingletonLock'))
  } catch {
    return null
  }

  const pid = parseSingletonLockPid(target, probe.hostname ?? os.hostname())

  if (pid === null || pid === (probe.selfPid ?? process.pid) || !(probe.isAlive ?? pidIsAlive)(pid)) {
    return null
  }

  const executable = (probe.readExecutable ?? readMacProcessExecutable)(pid)

  return executable ? resolveMacAppBundle(executable, 'darwin') : null
}
