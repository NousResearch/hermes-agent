import { execFile } from 'node:child_process'
import { existsSync } from 'node:fs'
import path from 'node:path'
import { promisify } from 'node:util'

import { buildDesktopBackendEnv } from '../backend-env'
import { hasProxyEnv, isGitNetworkError, withoutProxyEnv } from '../update-proxy'
import { resolveInstallationLauncher } from '../updater-process'
import { hiddenWindowsChildOptions } from '../windows-child-options'

import { updateProxyEnv } from './system-proxy-env'

import type { UpdaterStatusWire } from './index'

export interface SourceUpdate extends UpdaterStatusWire {}

export type SourceChannelName = 'stable' | 'canary' | 'main'

export interface SourceUpdateProbe {
  python: string | null
  git: string | null
  updateRoot: string
  hermesHome: string
  branch?: string
  channel?: SourceChannelName
  /** Persist this install's channel first (the About selector); the check then reports it. */
  setChannel?: SourceChannelName
  force?: boolean
  cachePath?: string
  branchConfigPath?: string
}

const execute: typeof execFile.__promisify__ = promisify(execFile)

/** The channels a source checkout can select from Settings. */
export function sourceChannelName(name: unknown): SourceChannelName {
  if (name !== 'stable' && name !== 'canary' && name !== 'main') {
    throw new Error('The update channel must be stable, canary, or main.')
  }

  return name
}

/** The probe's optional arguments, in the order source_check parses them. */
function probeFlags(probe: SourceUpdateProbe): string[] {
  const flags: [string, string | undefined][] = [
    ['--branch', probe.branch],
    ['--channel', probe.channel],
    ['--set-channel', probe.setChannel],
    ['--cache-path', probe.cachePath],
    ['--branch-config-path', probe.branchConfigPath]
  ]

  return [
    ...flags.flatMap(([flag, value]): string[] => (value ? [flag, value] : [])),
    ...(probe.force ? ['--force'] : [])
  ]
}

/**
 * Every update child's env: this process's env plus the system proxy when none
 * is set (#123387). The proxy env overrides process.env, so its extended
 * NO_PROXY is the one the children read (buildDesktopBackendEnv, spread after
 * it, sets only PYTHON* and PATH); it is empty whenever the user set a proxy.
 */
export async function sourceUpdateEnvironment(
  updateRoot: string,
  hermesHome: string,
  note?: (message: string) => void
): Promise<NodeJS.ProcessEnv> {
  return installationEnvironment(updateRoot, hermesHome, await updateProxyEnv(process.env, note, updateRoot, hermesHome))
}

/** The same without the proxy, for a child that only reads this machine: finding one can wait on the network. */
function installationEnvironment(
  updateRoot: string,
  hermesHome: string,
  proxy: NodeJS.ProcessEnv = {}
): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = {
    ...process.env,
    ...proxy,
    ...buildDesktopBackendEnv(),
    HERMES_HOME: hermesHome,
    HERMES_INSTALL_ROOT: updateRoot
  }

  delete env.HERMES_RUNTIME_DIR

  // A GUI launch can pin an installed SDK that the active linker cannot read.
  if (process.platform === 'darwin') {
    delete env.SDKROOT
  }

  return env
}

const ACTIVE_WORK_TIMEOUT_MS = 15_000

export interface SourceActiveWork {
  work: readonly unknown[]
  /** False when the update could only wait for some of it. */
  canStop: boolean
}

/**
 * What this device's own gateways are running (`hermes_cli/source_active_work.py`), whatever machine
 * serves the app. Empty when that cannot be told in time: the update then waits for it unasked.
 */
export async function readSourceActiveWork(
  probe: Pick<SourceUpdateProbe, 'hermesHome' | 'python' | 'updateRoot'>,
  log: (message: string) => void
): Promise<SourceActiveWork> {
  try {
    const managed = existsSync(path.join(probe.updateRoot, 'pm'))
    const command = managed ? resolveInstallationLauncher(probe.updateRoot, false, probe.hermesHome) : probe.python

    if (!command) {
      throw new Error('no interpreter for this installation')
    }

    const { stdout } = await execute(command, [managed ? '--run-module' : '-m', 'hermes_cli.source_active_work'], {
      cwd: probe.updateRoot,
      env: installationEnvironment(probe.updateRoot, probe.hermesHome),
      encoding: 'utf8',
      timeout: ACTIVE_WORK_TIMEOUT_MS
    })

    const answer = JSON.parse(stdout) as { active_work?: unknown; can_stop?: unknown }

    return { work: Array.isArray(answer.active_work) ? answer.active_work : [], canStop: answer.can_stop === true }
  } catch (error) {
    log(`[updates] could not tell what this device is running: ${error instanceof Error ? error.message : String(error)}`)

    return { work: [], canStop: false }
  }
}

/** Python owns config identity and publication checks; this bridge only transports them. */
export async function readSourceUpdate(probe: SourceUpdateProbe): Promise<SourceUpdate | null> {
  const env = { ...(await sourceUpdateEnvironment(probe.updateRoot, probe.hermesHome)), GIT_TERMINAL_PROMPT: '0' }

  try {
    const result = await readSourceUpdateWithEnv(probe, env)

    if (!result?.error || !hasProxyEnv(env) || !isGitNetworkError(result.message || '')) {
      return result
    }
  } catch (error) {
    if (!hasProxyEnv(env) || !isGitNetworkError(String(error))) {
      throw error
    }
  }

  // Bypass the cached transport failure when retrying without the unavailable proxy.
  return readSourceUpdateWithEnv({ ...probe, force: true }, withoutProxyEnv(env))
}

async function readSourceUpdateWithEnv(probe: SourceUpdateProbe, env: NodeJS.ProcessEnv): Promise<SourceUpdate | null> {
  // The install launcher boots PM's committed Python and dependency generation.
  // A PATH Python can import this checkout yet lack its selected dependencies.
  const managed = existsSync(path.join(probe.updateRoot, 'pm'))

  const launcher = managed
    ? resolveInstallationLauncher(probe.updateRoot, process.platform === 'win32', probe.hermesHome)
    : null

  if (managed && !launcher) {
    throw new Error('The source installation launcher is missing; repair this installation before checking updates.')
  }

  if (!managed && !probe.python) {
    throw new Error('No Python interpreter is available to check the source update channel.')
  }

  const args: string[] = [
    ...(managed
      ? ['--run-module', 'hermes_cli.source_check']
      : [
          '-c',
          // Inspect the target checkout's callable, not stderr strings or an editable
          // install elsewhere on sys.path. Exceptions inside a present probe propagate.
          'from pathlib import Path; import runpy; p = Path("hermes_cli/source_check.py"); entry = runpy.run_path(str(p)).get("main") if p.is_file() else None; entry() if callable(entry) else print("null")'
        ]),
    '--install-root',
    probe.updateRoot,
    '--home',
    probe.hermesHome,
    '--git',
    probe.git ?? '',
    ...probeFlags(probe)
  ]

  const command: string = (managed ? launcher : probe.python)!
  const viaCmd: boolean = process.platform === 'win32' && /\.cmd$/i.test(command)

  // Node refuses direct .cmd execFile; shell:true interpolates untrusted branch
  // and path arguments. Keep cmd.exe's one unavoidable parse fail-closed.
  if (viaCmd && [command, ...args].some((value: string): boolean => /["%&|<>^\r\n]/.test(value))) {
    throw new Error('The source check contains an unsafe Windows command argument.')
  }

  const result: { stdout: string; stderr: string } = await execute(
    viaCmd ? (process.env.ComSpec ?? 'cmd.exe') : command,
    viaCmd
      ? ['/d', '/v:off', '/s', '/c', `""${command}" ${args.map((arg: string): string => `"${arg}"`).join(' ')}"`]
      : args,
    hiddenWindowsChildOptions({
      cwd: probe.updateRoot,
      env,
      encoding: 'utf8',
      timeout: 360000,
      maxBuffer: 1024 * 1024,
      windowsVerbatimArguments: viaCmd
    })
  )

  const selection: SourceUpdate | null = JSON.parse(result.stdout) as SourceUpdate | null

  if (selection === null) {
    return null
  }

  if (typeof selection.supported !== 'boolean') {
    throw new Error('The source update check returned an invalid status.')
  }

  // The Python banner uses -1 for an available update with no exact count.
  if (selection.behind === -1) {
    selection.behind = null
  }

  return selection
}
