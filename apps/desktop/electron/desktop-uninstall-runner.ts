import { type ChildProcess, spawn } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'

import {
  buildPosixCleanupScript,
  buildWindowsCleanupScript,
  type DesktopUninstallResult,
  modeRemovesAgent,
  modeRemovesUserData,
  resolveRemovableAppPath,
  shouldRemoveAppBundle,
  uninstallArgsForMode,
  type UninstallSummaryDetails
} from './desktop-uninstall'
import { hiddenWindowsChildOptions } from './windows-spawn'

export interface ProbeUninstallSummaryDeps {
  agentRoot: string
  execPath: string
  fallbackSummary: () => UninstallSummaryDetails
  fileExists: (p: string) => boolean
  hermesHome: string
  platform: NodeJS.Platform
  env: NodeJS.ProcessEnv
  venvPython: string
}

export async function probeUninstallSummaryRunner(
  deps: ProbeUninstallSummaryDeps
): Promise<UninstallSummaryDetails> {
  if (!deps.fileExists(deps.venvPython)) {
    return deps.fallbackSummary()
  }

  return new Promise<UninstallSummaryDetails>(resolve => {
    let stdout = ''
    let settled = false

    const done = (value: UninstallSummaryDetails): void => {
      if (settled) {
        return
      }

      settled = true
      resolve(value)
    }

    try {
      const child: ChildProcess = spawn(
        deps.venvPython,
        ['-m', 'hermes_cli.main', 'uninstall', '--gui-summary'],
        hiddenWindowsChildOptions({
          cwd: deps.agentRoot,
          env: { ...deps.env, HERMES_HOME: deps.hermesHome, NO_COLOR: '1' },
          stdio: ['ignore', 'pipe', 'ignore']
        })
      )

      child.stdout?.on('data', (chunk: Buffer): void => {
        stdout += chunk.toString()
      })
      child.on('error', (): void => done(deps.fallbackSummary()))
      child.on('exit', (code: number | null): void => {
        if (code !== 0) {
          return done(deps.fallbackSummary())
        }

        try {
          const line: string = stdout.trim().split('\n').filter(Boolean).pop() || '{}'
          const parsed: UninstallSummaryDetails = JSON.parse(line)

          parsed.running_app_path = resolveRemovableAppPath(deps.execPath, deps.platform, deps.env)
          done(parsed)
        } catch {
          done(deps.fallbackSummary())
        }
      })
      setTimeout((): void => done(deps.fallbackSummary()), 8000)
    } catch {
      done(deps.fallbackSummary())
    }
  })
}

export interface RunDesktopUninstallDeps {
  agentRoot: string
  env: NodeJS.ProcessEnv
  errorMessage: (error: unknown) => string
  execPath: string
  fileExists: (p: string) => boolean
  findSystemPython: () => Promise<string | null>
  getTempPath: () => string
  hermesHome: string
  isPackaged: boolean
  isWindows: boolean
  log: (line: string) => void
  onQuitForHandoff: () => void
  platform: NodeJS.Platform
  releaseBackendLock: (root: string, reason: string) => Promise<void>
  venvPython: string
  venvRoot: string
}

export async function runDesktopUninstallRunner(
  mode: string,
  deps: RunDesktopUninstallDeps
): Promise<DesktopUninstallResult> {
  let uninstallArgs: string[]

  try {
    uninstallArgs = uninstallArgsForMode(mode)
  } catch (error) {
    return { ok: false, error: 'invalid-mode', message: deps.errorMessage(error) }
  }

  if (!deps.fileExists(deps.venvPython)) {
    return {
      ok: false,
      error: 'agent-missing',
      message: `Can't run the uninstaller: no Hermes agent venv at ${deps.venvRoot}.`
    }
  }

  let py = deps.venvPython
  let pythonPath: string | null = null

  if (modeRemovesAgent(mode)) {
    const sysPy = await deps.findSystemPython()

    if (sysPy) {
      py = sysPy
      pythonPath = deps.agentRoot
    } else if (deps.isWindows) {
      deps.log(
        '[uninstall] no system Python found for lite/full on Windows; falling back ' +
          'to the venv python — venv files locked by the running interpreter may ' +
          'remain and need manual deletion.'
      )
    }
  }

  const appPath = resolveRemovableAppPath(deps.execPath, deps.platform, deps.env)
  const removeBundle = shouldRemoveAppBundle(deps.isPackaged, appPath) ? appPath : null

  try {
    await deps.releaseBackendLock(deps.agentRoot, 'uninstall')
  } catch (error) {
    deps.log(`[uninstall] backend teardown errored (continuing): ${deps.errorMessage(error)}`)
  }

  const scriptArgs = {
    desktopPid: process.pid,
    pythonExe: py,
    pythonPath,
    agentRoot: deps.agentRoot,
    uninstallArgs,
    appPath: removeBundle,
    hermesHome: deps.hermesHome
  }

  let scriptPath: string
  let runner: string
  let runnerArgs: string[]

  try {
    if (deps.isWindows) {
      scriptPath = path.join(deps.getTempPath(), `hermes-uninstall-${Date.now()}.cmd`)
      fs.writeFileSync(scriptPath, buildWindowsCleanupScript(scriptArgs))
      runner = deps.env.ComSpec || 'cmd.exe'
      runnerArgs = ['/c', scriptPath]
    } else {
      scriptPath = path.join(deps.getTempPath(), `hermes-uninstall-${Date.now()}.sh`)
      fs.writeFileSync(scriptPath, buildPosixCleanupScript(scriptArgs), { mode: 0o755 })
      runner = '/bin/bash'
      runnerArgs = [scriptPath]
    }
  } catch (error) {
    return { ok: false, error: 'script-write-failed', message: deps.errorMessage(error) }
  }

  try {
    const child = spawn(runner, runnerArgs, {
      detached: true,
      stdio: 'ignore',
      windowsHide: true
    })

    child.unref()
  } catch (error) {
    return { ok: false, error: 'spawn-failed', message: deps.errorMessage(error) }
  }

  deps.log(
    `[uninstall] launched detached cleanup (${mode}): ${scriptPath} ` +
      `(removesAgent=${modeRemovesAgent(mode)} removesUserData=${modeRemovesUserData(mode)} bundle=${removeBundle || 'none'})`
  )

  deps.onQuitForHandoff()

  return { ok: true, mode, willRemoveAppBundle: Boolean(removeBundle), scriptPath }
}
