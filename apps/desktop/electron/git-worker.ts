import type { ChildProcess } from 'node:child_process'
import { tracingChannel } from 'node:diagnostics_channel'
import { parentPort, workerData } from 'node:worker_threads'

import {
  fileDiffVsHead,
  repoStatus,
  reviewDiff,
  reviewList,
  reviewPrList,
  reviewRevParse,
  reviewShipInfo
} from './git-review-ops'
import { execGit, killTimedGitChildren, setNoConsoleGitRoots } from './no-console-git'
import { binaryRuns } from './select-runnable-binary'

// Only Electron selects operations and binaries. Keep validation, Git config
// pins and result handling in the same implementation as the other platforms.
const operations = {
  binaryRuns,
  execGit,
  fileDiffVsHead,
  repoStatus,
  reviewDiff,
  reviewList,
  reviewPrList,
  reviewRevParse,
  reviewShipInfo
}

export type GitOperations = typeof operations
export type GitHost = Parameters<typeof setNoConsoleGitRoots>

const port = parentPort!
const { host, stopping }: { host: GitHost; stopping: Int32Array } = workerData
setNoConsoleGitRoots(...host)

// simple-git owns its spawn calls. Observe only this dedicated thread, so
// teardown also covers simple-git and gh without touching other app children.
const children = new Set<ChildProcess>()
tracingChannel('child_process.spawn').start.subscribe(event => {
  const { process: child } = event as { process: ChildProcess }
  child.once('spawn', () => {
    if (child.spawnfile !== 'taskkill') {
      children.add(child)
      child.once('close', () => children.delete(child))
    }
  })
})

interface Request {
  id: number
  method: keyof GitOperations
  args: unknown[]
}

// A worker can exit before the app asks it to quit. Reap here while the
// handles are still valid, never by sending a PID to a later main-loop task.
function reap() {
  if (Atomics.load(stopping, 0) === 2) {
    return
  }
  try {
    killTimedGitChildren(children)
  } finally {
    Atomics.store(stopping, 0, 2)
    Atomics.notify(stopping, 0)
  }
}
process.once('uncaughtExceptionMonitor', reap)
process.once('exit', reap)

port.on('message', async (request: Request | 'quit') => {
  if (request === 'quit') {
    // End this worker before a killed read can launch its next subprocess.
    process.exit(0)
  }
  if (Atomics.load(stopping, 0)) {
    return
  }

  const { id, method, args } = request
  try {
    const run = operations[method] as (...values: unknown[]) => Promise<unknown>
    const result = await run(...args)
    port.postMessage({ id, result })
  } catch (cause) {
    const { message, code, stderr } = cause as NodeJS.ErrnoException & { stderr?: string }
    port.postMessage({ id, error: { message, code, stderr } })
  }
})
