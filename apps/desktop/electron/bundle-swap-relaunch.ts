/**
 * Argv for relaunching into a bundle that an update swapped under a running app.
 *
 * A crash relaunch forces `--no-sandbox` to get a wedged app back up. An update restart runs the
 * same app again, so it keeps the renderer sandbox this launch had. Only Linux can lose it on the
 * way: a rebuilt `chrome-sandbox` belongs to the user, not to setuid root, and Chromium aborts on
 * such a helper unless `--disable-setuid-sandbox` selects the user-namespace sandbox. The order
 * below is the launcher's (`_desktop_linux_sandbox_fixup` in hermes_cli/main_desktop.py).
 */

import { execFile } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'
import { promisify } from 'node:util'

import { alreadyHasNoSandbox, buildNoSandboxRelaunchArgs } from './windows-sandbox-fallback'

const DISABLE_SETUID_SANDBOX = '--disable-setuid-sandbox'

export interface BundleSwapRelaunchHost {
  platform: NodeJS.Platform
  env: NodeJS.ProcessEnv
  /** The executable the relaunch starts; `chrome-sandbox` sits beside it. */
  executable: string
  /** lstat, so a symlinked helper is judged as a link and not followed. */
  lstat: (file: string) => Pick<fs.Stats, 'isFile' | 'mode' | 'uid'>
  usernsSandboxAvailable: () => Promise<boolean>
  log: (line: string) => void
}

/**
 * Whether Chromium's user-namespace sandbox starts here. AppArmor's restriction lets `unshare`
 * succeed while Chromium still aborts (hermes_cli/main_desktop_apparmor.py), so a restricted host
 * counts as unavailable.
 */
export async function usernsSandboxAvailable(readFile = fs.readFileSync, run = promisify(execFile)): Promise<boolean> {
  try {
    if (String(readFile('/proc/sys/kernel/apparmor_restrict_unprivileged_userns', 'utf8')).trim() === '1') {
      return false
    }
  } catch {
    // No such restriction on this kernel.
  }

  try {
    await run('unshare', ['--user', '--map-root-user', 'true'], { timeout: 5000 })

    return true
  } catch {
    return false
  }
}

function helperIsSetuidRoot({ executable, lstat }: BundleSwapRelaunchHost): boolean {
  try {
    const helper = lstat(path.join(path.dirname(executable), 'chrome-sandbox'))

    return helper.isFile() && helper.uid === 0 && (helper.mode & 0o4000) !== 0
  } catch {
    return false
  }
}

export async function bundleSwapRelaunchArgs(
  argv: readonly string[],
  overrides: Partial<BundleSwapRelaunchHost> = {}
): Promise<string[]> {
  const host: BundleSwapRelaunchHost = {
    platform: process.platform,
    env: process.env,
    executable: process.execPath,
    lstat: fs.lstatSync,
    usernsSandboxAvailable,
    log: console.warn,
    ...overrides
  }

  if (
    host.platform !== 'linux' ||
    alreadyHasNoSandbox(argv, host.env) ||
    argv.includes(DISABLE_SETUID_SANDBOX) ||
    helperIsSetuidRoot(host)
  ) {
    return [...argv]
  }

  if (await host.usernsSandboxAvailable()) {
    return [...argv, DISABLE_SETUID_SANDBOX]
  }

  // Without a usable sandbox Chromium would abort and the app would not come back from the update.
  host.log(
    '[updates] no usable renderer sandbox for the updated app; restarting with --no-sandbox. ' +
      'Quit and run `hermes desktop` from a terminal to restore it.'
  )

  return buildNoSandboxRelaunchArgs(argv)
}
