/**
 * The argv for relaunching into a bundle that was swapped under a running app.
 *
 * The update hand-off (`scripts/desktop-update/posix.sh`) refuses to bring the app back
 * unsandboxed: it requires a setuid helper, a working user-namespace sandbox, or an explicit
 * fallback. This relaunch used to force `--no-sandbox` through `buildNoSandboxRelaunchArgs()`.
 * That is right for the Windows crash legs — their job is to get a wedged app back up — and wrong
 * here, where the same app is re-executed after an in-app update: a sandboxed launch came back
 * unsandboxed and stayed that way until the next launcher start, with nothing user-visible saying so.
 *
 * So this re-derives the decision the way `hermes_cli/main_desktop.py` does, in the same order:
 *
 *   1. an unsandboxed parent stays unsandboxed — children inherit the decision;
 *   2. a parent already on the user-namespace lane keeps its `--disable-setuid-sandbox`;
 *   3. a helper that is root-owned and setuid backs the sandbox, so argv is unchanged;
 *   4. otherwise, when `unshare --user` works, the user-namespace lane keeps the sandbox —
 *      `--disable-setuid-sandbox`, which is also what the launcher emits in this case;
 *   5. only when neither can back it does the relaunch start unsandboxed, and the caller logs
 *      that with the repair, instead of doing it silently.
 *
 * A rebuilt bundle always ships a non-setuid `chrome-sandbox` (electron-builder builds as the
 * user), which is why rung 4 carries the common case and rung 5 stays a real outcome.
 */

import { spawnSync } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'

import { alreadyHasNoSandbox } from './windows-sandbox-fallback'

const DISABLE_SETUID_SANDBOX = '--disable-setuid-sandbox'
const NO_SANDBOX = '--no-sandbox'

/** Logged by the relaunch sites when this restart could not keep the renderer sandbox. */
export const SANDBOX_DROP_NOTICE =
  'this restart runs without the renderer sandbox: the swapped bundle has no root-owned setuid ' +
  'chrome-sandbox and the user-namespace sandbox does not start here. Starting the app again from ' +
  'a terminal (`hermes desktop`) restores it.'

export interface SandboxHelperStat {
  uid: number
  mode: number
  isFile: boolean
}

export interface BundleSwapRelaunchOptions {
  platform?: NodeJS.Platform | string
  env?: NodeJS.ProcessEnv
  /** The executable the relaunch starts; its sibling `chrome-sandbox` is the helper in play. */
  executable?: string
  /** lstat of the helper, or null when it cannot be inspected. Symlinks must not be followed. */
  statHelper?: (helperPath: string) => SandboxHelperStat | null
  /** Whether Chromium's unprivileged user-namespace sandbox starts here. */
  usernsSandboxAvailable?: () => boolean
}

export type SandboxLane = 'not-linux' | 'inherited-off' | 'userns' | 'setuid-helper' | 'no-sandbox'

export interface BundleSwapRelaunchDecision {
  args: string[]
  lane: SandboxLane
  /** True only when the parent had the sandbox and this relaunch does not. */
  droppedSandbox: boolean
}

/** The launcher's predicate, verbatim: a regular file, owned by root, with the setuid bit. */
export function sandboxHelperIsSetuidRoot(stat: SandboxHelperStat | null | undefined): boolean {
  return Boolean(stat && stat.isFile && stat.uid === 0 && (stat.mode & 0o4000) !== 0)
}

export function chromeSandboxPath(executable: string): string {
  return path.join(path.dirname(executable), 'chrome-sandbox')
}

function defaultStatHelper(helperPath: string): SandboxHelperStat | null {
  try {
    const stat = fs.lstatSync(helperPath)

    return { uid: stat.uid, mode: stat.mode, isFile: stat.isFile() }
  } catch {
    return null
  }
}

/**
 * The launcher's generic probe (`_desktop_linux_userns_sandbox_available`): the sandbox starts
 * when `unshare --user --map-root-user` exits 0. Fails closed, including when `unshare` is absent.
 */
export function usernsSandboxAvailable(
  spawn: typeof spawnSync = spawnSync,
  env: NodeJS.ProcessEnv = process.env
): boolean {
  try {
    const result = spawn('unshare', ['--user', '--map-root-user', 'true'], {
      stdio: 'ignore',
      timeout: 5000,
      env
    })

    return result.status === 0
  } catch {
    return false
  }
}

export function buildBundleSwapRelaunchArgs(
  argv: readonly string[],
  options: BundleSwapRelaunchOptions = {}
): BundleSwapRelaunchDecision {
  const args = Array.isArray(argv) ? [...argv] : []
  const platform = options.platform ?? process.platform

  // Chromium's sandbox helper is a Linux concern; macOS sandboxes without one and Windows has its
  // own AppContainer ladder, neither of which this relaunch may re-decide.
  if (platform !== 'linux') {
    return { args, lane: 'not-linux', droppedSandbox: false }
  }

  if (alreadyHasNoSandbox(args, options.env ?? process.env)) {
    return { args, lane: 'inherited-off', droppedSandbox: false }
  }

  if (args.includes(DISABLE_SETUID_SANDBOX)) {
    return { args, lane: 'userns', droppedSandbox: false }
  }

  const executable = options.executable ?? process.execPath
  const statHelper = options.statHelper ?? defaultStatHelper

  if (sandboxHelperIsSetuidRoot(statHelper(chromeSandboxPath(executable)))) {
    return { args, lane: 'setuid-helper', droppedSandbox: false }
  }

  const probeUserns = options.usernsSandboxAvailable ?? usernsSandboxAvailable

  if (probeUserns()) {
    args.push(DISABLE_SETUID_SANDBOX)

    return { args, lane: 'userns', droppedSandbox: false }
  }

  const withoutNoSandbox = args.filter(arg => arg !== NO_SANDBOX)
  withoutNoSandbox.push(NO_SANDBOX)

  return { args: withoutNoSandbox, lane: 'no-sandbox', droppedSandbox: true }
}
