import { spawn } from 'node:child_process'

import { appendUniquePathEntries, delimiterForPlatform, pathEnvKey } from './backend-env'
import { posixProcessState } from './update-marker'

// Login-shell PATH resolution for GUI launches.
//
// A desktop app launched from Finder/Dock (macOS launchd) or a desktop
// environment's launcher (Linux) inherits a minimal PATH such as
// /usr/bin:/bin:/usr/sbin:/sbin — none of the user's shell profiles ever run.
// backend-env.ts papers over the common cases with a static sane-entry list
// (Homebrew, /usr/local), but anything only a profile adds — ~/.local/bin,
// nvm/pyenv/asdf shims, ~/.cargo/bin, nix profiles — stays invisible to the
// backend process. That breaks tool availability checks (shutil.which), stdio
// MCP server spawns, and the Electron-side binary resolvers.
//
// Fix (same approach as VS Code's shell-environment resolution; ported from
// cline/cline#12429): run the user's shell once as an interactive login shell,
// capture $PATH between sentinel markers so profile banners can't corrupt the
// value, and merge it into process.env — login-shell entries first (so
// /opt/homebrew/bin wins), current-only entries appended (so dirs injected by
// the launching environment aren't lost).
//
// Failure hardening: a broken/slow shell profile must never brick app startup.
// Every attempt is bounded by a timeout, stdin is closed immediately, and any
// failure leaves PATH untouched.

const PATH_START = '__HERMES_LOGIN_PATH_START__'
const PATH_END = '__HERMES_LOGIN_PATH_END__'
const PROBE_COMMAND = "printf '%s' \"" + PATH_START + '${PATH}' + PATH_END + '"'
const ATTEMPT_TIMEOUT_MS = 5000
const MAX_OUTPUT_CHARS = 1024 * 1024 // execFile's default ceiling

function loginShellExecutable(env: any = process.env, platform = process.platform) {
  const shell = typeof env?.SHELL === 'string' ? env.SHELL.trim() : ''

  if (shell) {
    return shell
  }

  // macOS Catalina+ defaults to zsh; most Linux distros default to bash.
  return platform === 'darwin' ? '/bin/zsh' : '/bin/bash'
}

// Extract $PATH from between the sentinel markers. Uses the LAST start marker
// so a profile that echoes the environment (or the command line itself) can't
// poison the capture with an earlier partial match.
function extractSentinelPath(stdout) {
  const text = String(stdout || '')
  const start = text.lastIndexOf(PATH_START)

  if (start === -1) {
    return null
  }

  const valueStart = start + PATH_START.length
  const end = text.indexOf(PATH_END, valueStart)

  if (end === -1) {
    return null
  }

  return text.slice(valueStart, end).trim() || null
}

// Login-shell entries first (Homebrew/version-manager dirs win), then any
// current-only entries appended, duplicates and empties dropped.
function mergeLoginShellPath(loginPath, currentPath, { delimiter = ':' }: any = {}) {
  return appendUniquePathEntries([loginPath, currentPath], { delimiter })
}

// The probe shell runs in its own session (POSIX only; Windows never probes). An
// interactive shell (`-i`) in the app's session takes the launching terminal's
// foreground group, and a probe killed on timeout never hands it back: Ctrl+C
// in that terminal stops reaching the app. Its own group also lets the timeout
// stop whatever a hung profile started. execFile drops `detached` (it forwards a
// fixed option set), so this is the same contract on spawn, output ceiling
// included, except that the caller's own `data` listener holds the output.
function execProbe(file, args, { encoding, env, timeout }: any, callback) {
  const child = spawn(file, args, { detached: true, env, stdio: 'pipe', windowsHide: true })
  let received = 0

  const stop = () => {
    // Once the shell has exited, what is left is a background program its profile
    // meant to keep (an agent, a daemon) that merely holds the pipe: leave it be.
    // A busy main thread gets here before it hears of the exit: the shell is a zombie then.
    const exited = child.exitCode !== null || child.signalCode !== null

    if (child.pid && !exited && !String(posixProcessState(child.pid)).startsWith('Z')) {
      try {
        process.kill(-child.pid, 'SIGKILL')
      } catch {
        // Already gone; the close event settles.
      }
    }

    child.stdout.destroy()
    child.stderr.destroy()
  }

  const timer = setTimeout(stop, timeout)

  // Out of the terminal's reach, so quitting the app has to take a hung probe along,
  // without settling it: that would start the next attempt.
  const quit = () => {
    child.removeAllListeners('close')
    stop()
  }

  process.once('exit', quit)

  const settle = error => {
    clearTimeout(timer)
    process.off('exit', quit)
    callback(error)
  }

  child.stdout.setEncoding(encoding)
  child.stdout.on('data', chunk => {
    received += chunk.length

    if (received > MAX_OUTPUT_CHARS) {
      stop()
    }
  })
  child.stderr.resume()
  child.on('error', settle)
  child.on('close', () => settle(null))

  return child
}

function runProbe(shell, flags, execFileFn, timeoutMs, env): Promise<string | null> {
  return new Promise(resolve => {
    let settled = false
    let hardTimer: ReturnType<typeof setTimeout> | null = null
    let capturedStdout = ''

    const finish = value => {
      if (!settled) {
        settled = true

        if (hardTimer) {
          clearTimeout(hardTimer)
        }

        resolve(value)
      }
    }

    try {
      const child = execFileFn(
        shell,
        [...flags, PROBE_COMMAND],
        { encoding: 'utf8', env, timeout: timeoutMs, windowsHide: true },
        (_error, stdout) => {
          // A profile script may exit nonzero after the sentinel already
          // printed — trust the sentinel, not the exit code.
          finish(extractSentinelPath(stdout ?? capturedStdout))
        }
      )

      // Interactive shells with a broken rc can block reading stdin.
      child?.stdin?.end?.()

      // Mirror what the callback would have seen, so a sentinel that already
      // printed before a descendant wedged the pipe isn't thrown away below.
      child?.stdout?.on?.('data', chunk => {
        capturedStdout += chunk
      })

      // Kill the probe child directly before settling so a hung profile cannot park boot.
      hardTimer = setTimeout(() => {
        try {
          child?.kill?.('SIGKILL')
        } catch {
          // Hard settlement must not depend on kill succeeding.
        }

        finish(extractSentinelPath(capturedStdout))
      }, timeoutMs + 1000)
    } catch {
      finish(null)
    }
  })
}

async function captureLoginShellPath({
  env = process.env,
  platform = process.platform,
  execFileFn = execProbe,
  timeoutMs = ATTEMPT_TIMEOUT_MS
}: any = {}) {
  if (platform === 'win32') {
    // GUI apps on Windows inherit the user PATH from the registry env block;
    // the launchd-minimal-PATH problem is POSIX-only.
    return null
  }

  const shell = loginShellExecutable(env, platform)

  // -l sources ~/.zprofile / ~/.profile (where `brew shellenv` lives); -i
  // sources ~/.zshrc / ~/.bashrc (where nvm/pyenv-style managers live). Some
  // shells swallow combined -ilc with a non-tty stdin (macOS system bash 3.2
  // — see tests/tools/test_find_shell.py), so fall back to a plain login
  // shell before giving up.
  for (const flags of [['-ilc'], ['-lc']]) {
    const captured = await runProbe(shell, flags, execFileFn, timeoutMs, env)

    if (captured) {
      return captured
    }
  }

  return null
}

async function applyLoginShellPath({
  env = process.env,
  platform = process.platform,
  execFileFn = execProbe,
  timeoutMs = ATTEMPT_TIMEOUT_MS
}: any = {}) {
  if (platform === 'win32') {
    return { applied: false, reason: 'win32' }
  }

  const loginPath = await captureLoginShellPath({ env, platform, execFileFn, timeoutMs })

  if (!loginPath) {
    return { applied: false, reason: 'unresolved' }
  }

  const key = pathEnvKey(env, platform)
  const delimiter = delimiterForPlatform(platform)
  const merged = mergeLoginShellPath(loginPath, env?.[key] || '', { delimiter })

  if (!merged || merged === env?.[key]) {
    return { applied: false, reason: 'unchanged', path: merged }
  }

  env[key] = merged

  return { applied: true, path: merged }
}

// Single-flight: the warmup at app start and the await before the backend
// spawn share one resolution. Never rejects.
let _ensurePromise: Promise<any> | null = null

function ensureLoginShellPath(options: any = {}) {
  if (!_ensurePromise) {
    _ensurePromise = applyLoginShellPath(options).catch(error => ({
      applied: false,
      reason: String(error?.message || error)
    }))
  }

  return _ensurePromise
}

function resetLoginShellPathForTests() {
  _ensurePromise = null
}

export {
  applyLoginShellPath,
  captureLoginShellPath,
  ensureLoginShellPath,
  extractSentinelPath,
  loginShellExecutable,
  mergeLoginShellPath,
  resetLoginShellPathForTests
}
