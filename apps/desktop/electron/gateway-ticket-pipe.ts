import { type ChildProcessWithoutNullStreams, spawn } from 'node:child_process'
import { Worker } from 'node:worker_threads'

import { hiddenWindowsChildOptions } from './windows-child-options'

declare const __HERMES_TICKET_WORKER__: string

interface TicketLaunch {
  command: string
  cwd: string
  env: NodeJS.ProcessEnv
  script: string
}

export interface TicketPipe {
  started?: Promise<void>
  write: (line: string) => void
  stop: () => void
}

type Receive = (line: string) => void

/** The launcher and the protocol are identical whichever thread owns the pipes. */
export function startTicketChild(
  { command, cwd, env, script }: TicketLaunch,
  receive: Receive,
  closed: () => void
): TicketPipe {
  // SAFETY: stdin/stdout/stderr are explicitly piped.
  const child = spawn(
    command,
    ['-P', '-u', '-c', script],
    hiddenWindowsChildOptions({
      cwd,
      env,
      shell: false,
      stdio: ['pipe', 'pipe', 'pipe']
    })
  ) as ChildProcessWithoutNullStreams
  const stop = () => {
    if (!child.killed && child.exitCode === null && child.signalCode === null) {
      child.kill('SIGKILL')
    }
  }
  child.stderr.resume()
  child.stdout.setEncoding('utf8')
  child.stdout.on('data', data => receive(String(data)))
  child.on('error', stop)
  child.stdin.on('error', stop)
  child.once('close', closed)

  return { write: line => child.stdin.write(line), stop }
}

export interface TicketWorkerData {
  launch: TicketLaunch
  retired: Int32Array
}

// A helper can still be closing after its generation has been retired.
const outstanding = new Set<Promise<void>>()

export async function waitForTicketWorkers(): Promise<void> {
  if (outstanding.size === 0) {
    return
  }
  // An update must not proceed with the package still open, or hang on a
  // Windows process that has stopped responding to termination.
  const deadline = Promise.withResolvers<never>()
  const timer = setTimeout(() => deadline.reject(new Error('Gateway ticket helper failed to stop for update')), 5000)
  try {
    await Promise.race([Promise.all(outstanding), deadline.promise])
  } finally {
    clearTimeout(timer)
  }
}

export function openTicketPipe(launch: TicketLaunch, receive: Receive, closed: () => void): TicketPipe {
  if (process.platform !== 'win32' || typeof __HERMES_TICKET_WORKER__ !== 'string') {
    return startTicketChild(launch, receive, closed)
  }

  // Even asynchronous spawn waits for CreateProcess on Windows. Keep the
  // interpreter selected by the launcher and the app's ownership of the child.
  const retired = new Int32Array(new SharedArrayBuffer(4))
  const workerData: TicketWorkerData = { launch, retired }
  const worker = new Worker(__HERMES_TICKET_WORKER__, { eval: true, workerData })
  const started = Promise.withResolvers<void>()
  const done = Promise.withResolvers<void>()
  outstanding.add(done.promise)

  worker.on('message', (data: null | string) => {
    if (data === null) {
      started.resolve()
    } else {
      receive(data)
    }
  })
  worker.once('error', closed)
  worker.once('exit', () => {
    closed()
    outstanding.delete(done.promise)
    done.resolve()
  })

  return {
    started: started.promise,
    write: line => worker.postMessage(line),
    stop: () => {
      Atomics.store(retired, 0, 1)
      started.resolve()
      worker.postMessage(null)
    }
  }
}
