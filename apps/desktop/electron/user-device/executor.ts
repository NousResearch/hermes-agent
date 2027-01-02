// Runs one `device.exec` script on this computer: `bash -c` (`-lc` for a login
// shell), stdin piped in, stdout+stderr combined into one tail-capped buffer, a
// hard timeout, and a cancel that ends the whole process tree (POSIX: the
// child's process group; Windows: a private job). The tree is killed only on
// timeout or cancel: a script that backgrounds a job (`server &`, a nohup wrapper)
// returns when the shell exits, and the job keeps running.
import { type ChildProcess, spawn } from 'node:child_process'
import path, { resolve } from 'node:path'

import { type DeviceTool, shellPath } from './descriptor'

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
  /** The cua-driver commands must run with. */
  cuaDriver?: null | string
  /** Used where this computer has no working copy of its own. */
  tools?: DeviceTool[]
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

/**
 * Defines and runs `_hermes_device_tools`, which puts what Hermes supplies on PATH. The user's own Python, Node, uv, rg
 * or git always wins, also over a stand-in the OS put before it on PATH (Microsoft Store aliases, and macOS's
 * /usr/bin/python3 and git without the developer tools, which open an installer dialog). Python from the Store is the
 * user's own: it adds a versioned alias (pm/user_facing.py `_python_stub_dir`). A backend sources its saved PATH after
 * this, so a current one calls the function again (terminal_backends/device.py). It starts no process except on that
 * macOS path: each one costs tens of milliseconds in Git Bash.
 */
export function toolsPrelude(spec: Pick<DeviceExecSpec, 'cuaDriver' | 'tools'>, platform: NodeJS.Platform): string {
  const folder = (dir: string) => quote(shellPath(dir, platform))
  const calls = (spec.tools ?? []).map(({ commands, dir }) => `_hermes_tool ${folder(dir)} ${commands.join(' ')}`)

  if (spec.cuaDriver) {
    const dir = folder(path.dirname(spec.cuaDriver))
    // Once: moved to the front again, it could pass a virtual environment the agent activated since.
    calls.push(`case ":$PATH:" in *:${dir}:*) ;; *) PATH=${dir}:$PATH ;; esac`)
  }

  if (!calls.length) {
    return ''
  }

  return `${supplyFunction(platform)}_hermes_device_tools() {
  ${calls.join('\n  ')}
  return 0
}
_hermes_device_tools
`
}

/** `_hermes_tool <folder> <command>…`: fails when the computer has none of the commands, and PATH got the folder. */
function supplyFunction(platform: NodeJS.Platform): string {
  const standIn =
    platform === 'darwin'
      ? '[ "$at" = /usr/bin ] && ! /usr/bin/xcode-select -p >/dev/null 2>&1'
      : '[[ $at = */Microsoft/WindowsApps && $name = python* ]] && ! compgen -G "$at/python3.*.exe" >/dev/null'

  return `_hermes_tool() {
  local dir=$1 all="$PATH:" rest="$PATH:" at name hidden= before=; shift
  while [ -n "$rest" ]; do
    at=\${rest%%:*}; rest=\${rest#*:}
    [ -n "$at" ] || continue
    for name in "$@"; do
      [ -x "$at/$name" ] && [ ! -d "$at/$name" ] || continue
      if ${standIn}; then
        [ -n "$hidden" ] || before=\${all%"$at:$rest"}
        hidden=1; continue
      fi
      if [ -n "$hidden" ]; then PATH=$before$at:$dir:\${all#"$before"}; PATH=\${PATH%:}; fi
      return 0
    done
  done
  PATH=$dir:$PATH
  return 1
}
`
}

/** Whether this computer lacks one of *tools*, each a list of commands, in the shell an agent's first command gets. */
export async function lacksTool(tools: string[][], spec: Omit<DeviceExecSpec, 'command' | 'login' | 'timeoutMs'>): Promise<boolean> {
  const checks = tools.map(commands => `_hermes_tool /nonexistent ${commands.join(' ')} || echo _hermes_lacks_one`)
  const command = `${supplyFunction(process.platform)}${checks.join('\n')}\necho _hermes_looked`
  const { output } = await runDeviceExec({ ...spec, command, login: true, timeoutMs: 20_000 }).done
  // A shell profile that hangs or ends the shell says nothing: assume one is missing, the computer's own still win.
  return output.includes('_hermes_lacks_one') || !output.includes('_hermes_looked')
}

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
  const args = [spec.login ? '-lc' : '-c', toolsPrelude(spec, process.platform) + scriptFor(spec)]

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
