// Runs one `device.exec` script on this computer: `bash -c` (`-lc` for a login
// shell), stdin piped in, stdout+stderr combined into one tail-capped buffer, a
// hard timeout, and a cancel that ends the whole process tree (POSIX: the
// child's process group; Windows: a private job). The tree is killed only on
// timeout or cancel: a script that backgrounds a job (`server &`, a nohup wrapper)
// returns when the shell exits, and the job keeps running.
import { type ChildProcess, spawn } from 'node:child_process'
import { resolve } from 'node:path'

import { shellPath } from './descriptor'

let deviceRipgrep: (() => string | null) | undefined

export function setDeviceRipgrep(resolve: (() => string | null) | undefined): void {
  deviceRipgrep = resolve
}

/** The last this many bytes of output are kept; earlier output is dropped and `truncated` set. */
export const DEVICE_EXEC_OUTPUT_CAP = 1024 * 1024

export const DEVICE_EXEC_TIMEOUT_EXIT = 124
export const DEVICE_EXEC_CANCEL_EXIT = 130

/**
 * After the shell exits, how long output is still collected before the answer goes back. A
 * backgrounded job inherits the stdout pipe, so 'close' would wait for that job to end.
 */
export const DEVICE_EXEC_DRAIN_MS = 250

export interface DeviceExecSpec {
  shell: string
  command: string
  login: boolean
  /** Shell-form directory to `cd` into first (Git Bash form on Windows). */
  cwd?: null | string
  stdin?: null | string
  timeoutMs: number
  env: NodeJS.ProcessEnv
  /** Native dir the child starts in before any `cd`. */
  spawnCwd: string
  isWindows: boolean
  outputCap?: number
}

export interface DeviceExecOutcome {
  output: string
  exit_code: number
  truncated: boolean
}

export interface RunningDeviceExec {
  done: Promise<DeviceExecOutcome>
  cancel: () => void
}

const quote = (value: string) => `'${value.replace(/'/g, `'\\''`)}'`

/** The script with its `cd` prefix: a missing cwd fails the command instead of running elsewhere. */
export const scriptFor = (spec: Pick<DeviceExecSpec, 'command' | 'cwd'>) =>
  spec.cwd ? `cd -- ${quote(spec.cwd)} || exit 126\n${spec.command}` : spec.command

/** Keeps the most recent `cap` bytes of a stream. */
class TailBuffer {
  private chunks: Buffer[] = []
  private size = 0
  truncated = false

  constructor(private readonly cap: number) {}

  push(chunk: Buffer) {
    this.chunks.push(chunk)
    this.size += chunk.length

    while (this.size > this.cap && this.chunks.length) {
      const excess = this.size - this.cap
      const head = this.chunks[0]

      this.truncated = true

      if (head.length <= excess) {
        this.chunks.shift()
        this.size -= head.length
      } else {
        this.chunks[0] = head.subarray(excess)
        this.size -= excess
      }
    }
  }

  text(): string {
    const joined = Buffer.concat(this.chunks)
    // A cut can land inside a UTF-8 sequence: skip its continuation bytes.
    let start = 0

    while (this.truncated && start < joined.length && start < 4 && (joined[start] & 0xc0) === 0x80) {
      start += 1
    }

    return joined.subarray(start).toString('utf8')
  }
}

function killTree(child: ChildProcess, isWindows: boolean) {
  if (!child.pid) {
    return
  }

  if (isWindows) {
    // The host owns the only job handle. PID traversal misses MSYS children
    // whose intermediate parent has already exited.
    child.kill()

    return
  }

  try {
    process.kill(-child.pid, 'SIGKILL')
  } catch {
    // Group already gone.
  }
}

// The bundled main entry and its chunks live at dist/ depth.
function windowsExecHost(): string {
  return resolve(import.meta.dirname, 'native', `win32-${process.arch}`, 'device-exec-host.exe').replace(
    /\.asar(?=[/\\])/g,
    '.asar.unpacked'
  )
}

export function runDeviceExec(spec: DeviceExecSpec, host?: string): RunningDeviceExec {
  const output = new TailBuffer(spec.outputCap ?? DEVICE_EXEC_OUTPUT_CAP)
  // A device session sources a PATH snapshot. Bind just rg for this invocation, never a directory of commands.
  const rg = deviceRipgrep?.()
  const prefix = rg
    ? `_hermes_rg=${quote(shellPath(rg, process.platform))}\nrg() { [ -n "\${_hermes_rg-}" ] || return 127; "$_hermes_rg" "$@"; }\n`
    : ''
  const args = [spec.login ? '-lc' : '-c', prefix + scriptFor(spec)]

  const executable = spec.isWindows ? (host ?? windowsExecHost()) : spec.shell
  const child = spawn(executable, spec.isWindows ? [spec.shell, ...args] : args, {
    cwd: spec.spawnCwd,
    detached: !spec.isWindows,
    env: spec.env,
    stdio: ['pipe', 'pipe', 'pipe'],
    windowsHide: true
  })

  let ended: null | { code: number; note: string } = null
  let settled = false

  const stop = (code: number, note: string) => {
    if (ended || settled) {
      return
    }

    ended = { code, note }
    killTree(child, spec.isWindows)
  }

  const done = new Promise<DeviceExecOutcome>(resolve => {
    const timer = setTimeout(
      () => stop(DEVICE_EXEC_TIMEOUT_EXIT, `\n[Command timed out after ${Math.round(spec.timeoutMs / 1000)}s]`),
      spec.timeoutMs
    )

    let collect = (chunk: Buffer) => output.push(chunk)

    const settle = (outcome: DeviceExecOutcome) => {
      if (settled) {
        return
      }

      settled = true
      clearTimeout(timer)
      // A background job may still write to the inherited pipe: keep draining it, so the job never
      // blocks on a full pipe or dies of SIGPIPE, but drop what it says.
      collect = () => undefined
      resolve(outcome)
    }

    const finish = (code: null | number) => {
      const stopped = ended as null | { code: number; note: string }

      settle({
        exit_code: stopped ? stopped.code : (code ?? 1),
        output: stopped ? `${output.text()}${stopped.note}` : output.text(),
        truncated: output.truncated
      })
    }

    child.stdout.on('data', chunk => collect(chunk))
    child.stderr.on('data', chunk => collect(chunk))
    child.on('error', error =>
      settle({ exit_code: 127, output: `${output.text()}${error.message}`, truncated: output.truncated })
    )
    child.on('exit', code => {
      const drain = setTimeout(() => finish(code), DEVICE_EXEC_DRAIN_MS)

      child.once('close', () => {
        clearTimeout(drain)
        finish(code)
      })
    })
  })

  // A script that never reads stdin closes the pipe early; that EPIPE is not an error.
  child.stdin.on('error', () => undefined)
  child.stdin.end(spec.stdin ?? '')

  return { cancel: () => stop(DEVICE_EXEC_CANCEL_EXIT, '\n[Command cancelled]'), done }
}
