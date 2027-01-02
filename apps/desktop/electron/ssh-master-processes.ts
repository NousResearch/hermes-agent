// The local processes behind a shared SSH connection, recorded while it is known to be ours, so that a master
// which stops answering its socket can still be ended. A process is its pid AND its start time: a pid alone may
// since have gone to an unrelated process, and a command line that mentions the socket proves nothing.

import { execFile } from 'node:child_process'
import { promisify } from 'node:util'

import { processCreateTime } from './update-marker'

export interface ProcessIdentity {
  pid: number
  startedAt: number
}

// Reading one process's start time twice can differ by a clock adjustment of up to a second.
const START_TIME_SLACK_S = 1.5

const masters = new Map<string, ProcessIdentity[]>()

async function identify(pid: number): Promise<ProcessIdentity[]> {
  const startedAt = await processCreateTime(pid)

  return startedAt === null ? [] : [{ pid, startedAt }]
}

// `ssh -f` moves the master into a session of its own and leaves its ProxyCommand in the group it was dialed in.
// The dialing ssh, whose pid names that group, has exited: a live process with that pid is a stranger's group.
async function groupMembers(group: number): Promise<number[]> {
  const { stdout } = await promisify(execFile)('ps', ['-ax', '-o', 'pid=,pgid='], {
    maxBuffer: 32 * 1024 * 1024,
    timeout: 5_000
  })

  const rows = stdout.split('\n').map(line => line.trim().split(/\s+/).map(Number))

  return rows.some(([pid]) => pid === group) ? [] : rows.filter(([, pgid]) => pgid === group).map(([pid]) => pid)
}

/** Record the master now answering on `controlPath`; `dialGroup` when this process just dialed it. */
export async function rememberMaster(controlPath: string, masterPid: number, dialGroup?: number): Promise<void> {
  if (!dialGroup && masters.get(controlPath)?.some(({ pid }) => pid === masterPid)) {
    return
  }

  const pids = new Set([masterPid, ...(dialGroup ? await groupMembers(dialGroup) : [])])
  masters.set(controlPath, (await Promise.all([...pids].map(identify))).flat())
}

export function forgetMaster(controlPath: string): void {
  masters.delete(controlPath)
}

/** End the recorded processes of `controlPath` that are still the same processes. Returns how many. */
export async function stopMaster(controlPath: string): Promise<number> {
  const recorded = masters.get(controlPath) ?? []
  masters.delete(controlPath)
  let stopped = 0

  for (const { pid, startedAt } of recorded) {
    const now = await processCreateTime(pid)

    if (now === null || Math.abs(now - startedAt) > START_TIME_SLACK_S) {
      continue
    }

    try {
      process.kill(pid, 'SIGKILL')
      stopped += 1
    } catch {
      // already gone
    }
  }

  return stopped
}
