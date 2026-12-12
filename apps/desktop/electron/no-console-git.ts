// Electron is a GUI-subsystem process, so a direct git.exe spawn allocates its
// own console even when Node's windowsHide is set. windowsHide is SW_HIDE and,
// from a console-less parent, does not stop that flash (hermes_cli/_subprocess_compat.py).
//
// The flag that does is CREATE_NO_WINDOW (0x08000000). A console-subsystem
// python.exe started with that flag owns one hidden console; git is then
// spawned from that host with the same flag, and the git argv is forwarded
// unchanged. simple-git cannot take a creation flag, so its binary tuple is
// [python, this host script].

import { type ChildProcess, execFile, execFileSync, spawn, type SpawnOptions } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { StringDecoder } from 'node:string_decoder'

export const CREATE_NO_WINDOW = 0x08000000

export const NO_CONSOLE_GIT_SCRIPT = `import json, os, subprocess, sys
git = json.loads(os.environ["HERMES_GIT_ARGV0"])
argv = [git, *sys.argv[1:]]
kwargs = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
if sys.platform == "win32" or os.environ.get("HERMES_GIT_NO_CONSOLE") == "1":
    kwargs["creationflags"] = 0x08000000
if os.environ.get("HERMES_GIT_DRY_RUN") == "1":
    sys.stdout.write(json.dumps({"argv": argv, "creationflags": kwargs.get("creationflags", 0)}))
    raise SystemExit(0)
proc = subprocess.run(argv, **kwargs)
sys.stdout.buffer.write(proc.stdout or b"")
sys.stderr.buffer.write(proc.stderr or b"")
code = proc.returncode
raise SystemExit(code if isinstance(code, int) and code >= 0 else 1)
`

const PIPED_STDIO = ['ignore', 'pipe', 'pipe'] as const

export interface NoConsoleGitPlan {
  command: string
  args: string[]
  env: NodeJS.ProcessEnv
  windowsHide: boolean
  stdio: ['ignore', 'pipe', 'pipe']
  creationFlags: number
}

export interface NoConsoleGitHost {
  isWindows: true
  pythonBin: string
  scriptPath: string
}

let configuredRoots: string[] = []

export function setNoConsoleGitRoots(roots: Array<string | null | undefined | false>) {
  configuredRoots = roots.filter((root): root is string => Boolean(root))
}

function isPythonW(candidate: string) {
  return path.win32.basename(candidate).toLowerCase() === 'pythonw.exe'
}

function isWindowsAppsStub(candidate: string) {
  return candidate.replace(/\\/g, '/').toLowerCase().includes('/windowsapps/')
}

export function resolveNoConsolePython({
  isWindows,
  env = process.env,
  roots = configuredRoots,
  fileExists = fs.existsSync
}: {
  isWindows: boolean
  env?: NodeJS.ProcessEnv
  roots?: string[]
  fileExists?: (candidate: string) => boolean
}): string | null {
  if (!isWindows) {
    return null
  }

  const candidates: string[] = []
  const override = env.HERMES_DESKTOP_PYTHON

  if (override) {
    candidates.push(override)
  }

  const hermesRoot = env.HERMES_DESKTOP_HERMES_ROOT
  const searchRoots = hermesRoot ? [hermesRoot, ...roots] : roots

  for (const root of searchRoots) {
    if (!root) {
      continue
    }

    candidates.push(path.win32.join(root, '.venv', 'Scripts', 'python.exe'))
    candidates.push(path.win32.join(root, 'venv', 'Scripts', 'python.exe'))
  }

  for (const candidate of candidates) {
    if (!candidate || isPythonW(candidate) || isWindowsAppsStub(candidate)) {
      continue
    }

    try {
      if (fileExists(candidate)) {
        return candidate
      }
    } catch {
      continue
    }
  }

  return null
}

export function ensureNoConsoleGitScript(dir = os.tmpdir()) {
  const scriptPath = path.join(dir, 'hermes-no-console-git.py')

  try {
    if (fs.readFileSync(scriptPath, 'utf8') === NO_CONSOLE_GIT_SCRIPT) {
      return scriptPath
    }
  } catch {
    // Missing or unreadable: rewrite below.
  }

  fs.writeFileSync(scriptPath, NO_CONSOLE_GIT_SCRIPT, { encoding: 'utf8', mode: 0o600 })

  return scriptPath
}

// The MSIX package ships a real python next to the bundled git. A process
// outside the package tree cannot CreateProcess a binary inside it (WinError 5),
// so when the git binary lives under /windowsapps/ the host python must come
// from the same package tree. gitBin looks like
// <pkgRoot>/app/resources/agent-payload/tools/git-<ver>/cmd/git.exe, so the
// tools dir is three levels up and the python is a sibling under python-*.
export function bundledPayloadPythonFor(
  gitBin: string,
  fileExists = fs.existsSync,
  readdir = fs.readdirSync
): string | null {
  const normalized = gitBin.replace(/\\/g, '/').toLowerCase()
  if (!normalized.includes('/windowsapps/')) {
    return null
  }

  let toolsDir = gitBin
  for (let i = 0; i < 3; i += 1) {
    toolsDir = path.win32.dirname(toolsDir)
  }

  let entries: string[]
  try {
    entries = readdir(toolsDir)
  } catch {
    return null
  }

  for (const entry of entries) {
    if (!entry.toLowerCase().startsWith('python-')) {
      continue
    }
    const candidate = path.win32.join(toolsDir, entry, 'python.exe')
    try {
      if (fileExists(candidate)) {
        return candidate
      }
    } catch {
      continue
    }
  }

  return null
}

export function windowsGitHost(
  isWindows = process.platform === 'win32',
  gitBin?: string | null,
  {
    bundledPythonFor = bundledPayloadPythonFor,
    resolvePython = () => resolveNoConsolePython({ isWindows: true }),
    ensureScript = ensureNoConsoleGitScript
  }: {
    bundledPythonFor?: (gitBin: string) => string | null
    resolvePython?: () => string | null
    ensureScript?: () => string
  } = {}
): NoConsoleGitHost | null {
  if (!isWindows) {
    return null
  }

  // When the git binary lives inside the MSIX package tree, the host python
  // must come from the same tree: a python outside the package cannot
  // CreateProcess a binary inside it (WinError 5).
  const bundledPython = gitBin ? bundledPythonFor(gitBin) : null
  const pythonBin = bundledPython || resolvePython()

  if (!pythonBin) {
    return null
  }

  try {
    return { isWindows: true, pythonBin, scriptPath: ensureScript() }
  } catch {
    return null
  }
}

export function noConsoleGitEnv(base: NodeJS.ProcessEnv | undefined, gitBin: string): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = {}

  for (const [key, value] of Object.entries(base || {})) {
    if (value !== undefined) {
      env[key] = value
    }
  }

  env.HERMES_GIT_ARGV0 = JSON.stringify(gitBin || 'git')

  if (!env.GIT_TERMINAL_PROMPT) {
    env.GIT_TERMINAL_PROMPT = '0'
  }

  return env
}

export function planNoConsoleGitSpawn({
  gitBin,
  args,
  isWindows = false,
  pythonBin = null,
  scriptPath = null,
  env
}: {
  gitBin: string
  args: string[]
  isWindows?: boolean
  pythonBin?: string | null
  scriptPath?: string | null
  env?: NodeJS.ProcessEnv
}): NoConsoleGitPlan {
  if (isWindows && pythonBin && scriptPath) {
    return {
      command: pythonBin,
      args: [scriptPath, ...args],
      env: noConsoleGitEnv(env, gitBin),
      windowsHide: true,
      stdio: [...PIPED_STDIO],
      creationFlags: CREATE_NO_WINDOW
    }
  }

  return {
    command: gitBin || 'git',
    args,
    env: { ...(env || {}) },
    windowsHide: Boolean(isWindows),
    stdio: [...PIPED_STDIO],
    creationFlags: 0
  }
}

export function simpleGitBinary(
  gitBin: string | undefined,
  host?: { isWindows: boolean; pythonBin?: string | null; scriptPath?: string | null } | null
): string | [string, string] {
  if (host?.isWindows && host.pythonBin && host.scriptPath) {
    return [host.pythonBin, host.scriptPath]
  }

  return gitBin || 'git'
}

export function hiddenGitSpawnSpec(
  gitBin: string,
  args: string[],
  options: SpawnOptions & { isWindows?: boolean } = {}
) {
  const isWindows = options.isWindows ?? process.platform === 'win32'
  const host = isWindows ? windowsGitHost(true, gitBin) : null

  const plan = planNoConsoleGitSpawn({
    gitBin,
    args,
    isWindows,
    pythonBin: host?.pythonBin ?? null,
    scriptPath: host?.scriptPath ?? null,
    env: (options.env as NodeJS.ProcessEnv | undefined) || process.env
  })

  const { isWindows: _ignored, ...rest } = options

  return {
    command: plan.command,
    args: plan.args,
    creationFlags: plan.creationFlags,
    options: {
      ...rest,
      env: plan.env,
      windowsHide: plan.windowsHide || rest.windowsHide,
      stdio: rest.stdio ?? plan.stdio
    }
  }
}

// Timed commands still running. On POSIX they lead their own process group,
// so nothing reaches them when the app exits unless we do it here (#125243:
// probes and their promisor fetches outliving a restart, reparented to PID 1).
const timedChildren = new Set<ChildProcess>()

const TASKKILL_OPTIONS = { windowsHide: true, timeout: 5000 }

// On Windows a root that already exited has no tree left for taskkill /T to
// walk, and its pid may already belong to someone else. A POSIX group
// outlives its leader, so it is always signaled.
function hasTreeToKill(child: ChildProcess): child is ChildProcess & { pid: number } {
  if (!child.pid) {
    return false
  }

  return process.platform !== 'win32' || (child.exitCode === null && child.signalCode === null)
}

function killGroup(child: ChildProcess & { pid: number }): void {
  try {
    process.kill(-child.pid, 'SIGKILL')
  } catch {
    child.kill('SIGKILL')
  }
}

/** Kill every timed git command still running, with its descendants. For app quit. */
export function killTimedGitChildren(): void {
  const live = [...timedChildren].filter(hasTreeToKill)
  timedChildren.clear()

  if (process.platform !== 'win32') {
    live.forEach(killGroup)

    return
  }

  if (live.length === 0) {
    return
  }

  // One synchronous call for every tree: will-quit cannot wait on N serial ones.
  try {
    execFileSync('taskkill', [...live.flatMap(child => ['/PID', String(child.pid)]), '/T', '/F'], {
      ...TASKKILL_OPTIONS,
      stdio: 'ignore'
    })
  } catch {
    live.forEach(child => child.kill('SIGKILL'))
  }
}

export function execGit(
  gitBin: string,
  args: string[],
  options: { cwd?: string; env?: NodeJS.ProcessEnv; timeoutMs?: number; maxOutputBytes?: number } = {}
): Promise<{ code: number | null; stdout: string; stderr: string }> {
  const bounded = Boolean(options.timeoutMs || options.maxOutputBytes)

  const spec = hiddenGitSpawnSpec(gitBin, args, {
    cwd: options.cwd,
    env: options.env,
    // Bounded commands own a POSIX group so a promisor fetch cannot outlive
    // the git process. On Windows taskkill follows the Python host's tree.
    detached: bounded && process.platform !== 'win32',
    stdio: ['ignore', 'pipe', 'pipe']
  })

  return new Promise((resolve, reject) => {
    const child = spawn(spec.command, spec.args, spec.options)
    let stdout = ''
    let stderr = ''
    let outputBytes = 0
    let settled = false
    let timeoutError: (NodeJS.ErrnoException & { stderr?: string }) | undefined

    const finish = (error?: Error, code: number | null = child.exitCode) => {
      if (settled) {
        return
      }

      settled = true

      if (timer) {
        clearTimeout(timer)
      }

      if (error) {
        reject(error)

        return
      }

      resolve({ code, stdout, stderr })
    }

    // Kill the command's tree and fail with *error* (a timeout or an output overflow).
    const abort = (error: NodeJS.ErrnoException & { stderr?: string }) => {
      if (timeoutError) {
        return
      }

      timeoutError = error

      const done = () => {
        // Pipes held by descendants must not keep Electron alive after a
        // failed tree kill. The timeout remains a failure, never exit 0.
        child.stdout?.destroy()
        child.stderr?.destroy()
        timedChildren.delete(child)
        finish(timeoutError)
      }

      if (!hasTreeToKill(child)) {
        done()
      } else if (process.platform === 'win32') {
        execFile('taskkill', ['/PID', String(child.pid), '/T', '/F'], TASKKILL_OPTIONS, error => {
          if (error) {
            child.kill('SIGKILL')
          }

          done()
        })
      } else {
        killGroup(child)
        done()
      }
    }

    const timer = options.timeoutMs
      ? setTimeout(
          () => abort(Object.assign(new Error('git timed out'), { code: 'ETIMEDOUT', stderr })),
          options.timeoutMs
        )
      : null

    // Counted in bytes as they arrive, so an oversized output is cut off rather than buffered. One
    // streaming decoder per stream: a character split across two chunks still decodes whole.
    const capture = (chunk: Buffer, decoder: StringDecoder) => {
      outputBytes += chunk.length

      if (options.maxOutputBytes && outputBytes > options.maxOutputBytes) {
        abort(Object.assign(new Error('git output too large'), { code: 'EMAXBUFFER', stderr }))
      }

      return timeoutError ? '' : decoder.write(chunk)
    }

    const stdoutDecoder = new StringDecoder('utf8')
    const stderrDecoder = new StringDecoder('utf8')

    child.stdout?.on('data', chunk => {
      stdout += capture(chunk, stdoutDecoder)
    })
    child.stderr?.on('data', chunk => {
      stderr += capture(chunk, stderrDecoder)
    })

    if (bounded) {
      timedChildren.add(child)
      child.once('close', () => timedChildren.delete(child))
    }

    child.once('error', error => {
      timedChildren.delete(child)
      finish(error)
    })
    child.once('close', code => {
      // On Windows wait for taskkill's completion, not just the root's exit.
      if (!timeoutError) {
        stdout += stdoutDecoder.end()
        stderr += stderrDecoder.end()
        finish(undefined, code)
      }
    })
  })
}
