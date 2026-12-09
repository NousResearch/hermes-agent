// The hermes:user-device:* IPC surface: an agent's settings page reads/sets
// that agent's mode, the renderer relays the four `device.*` server requests
// (with the agent each came from) and, after the consent card, asks for a
// grant. Main owns the authority (see authority.ts); a mode change is broadcast
// so every window re-declares on its remote connections.
import fs from 'node:fs'
import path from 'node:path'

import { app, BrowserWindow, ipcMain } from 'electron'

import {
  isUserDeviceMode,
  type UserDeviceAgent,
  type UserDeviceState,
  withAgentUserDeviceMode
} from '../../../shared/src/user-device'
import { applyWindowsMsysBashEnvDefaults } from '../windows-msys-bash-env'

import { UserDeviceAuthority } from './authority'
import { type DescriptorHost, detectDeviceFacts, type DeviceFacts, realDescriptorHost } from './descriptor'
import { runDeviceExec } from './executor'
import { readUserDeviceSettings, USER_DEVICE_SETTINGS_FILE, writeUserDeviceSettings } from './settings'

export const USER_DEVICE_CHANGED_CHANNEL = 'hermes:user-device:changed'

/**
 * Never hand the agent the app's secrets or the package manager's dev env: anything named like a
 * credential (tokens, secrets, passwords, keys), the app's own HERMES_* settings (the remote
 * connection token among them), and npm/pnpm/Electron launch state. PATH, HOME, locale stay.
 */
const STRIPPED_ENV = [
  /TOKEN/i,
  /SECRET/i,
  /PASSWORD/i,
  /PASSWD/i,
  /CREDENTIAL/i,
  /_KEY$/i,
  /^HERMES_/i,
  /^npm_config_/i,
  /^npm_package_/i,
  /^pnpm_config_/i,
  /^ELECTRON_/i
]

export function deviceExecEnv(
  base: NodeJS.ProcessEnv,
  isWindows: boolean,
  cuaDriver: null | string
): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = {}

  for (const [key, value] of Object.entries(base)) {
    if (!STRIPPED_ENV.some(pattern => pattern.test(key))) {
      env[key] = value
    }
  }

  // Put the chosen cua-driver first on PATH so `cua-driver call ...` names it, not another copy.
  if (cuaDriver) {
    const pathKey = Object.keys(env).find(key => key.toUpperCase() === 'PATH') ?? 'PATH'

    env[pathKey] = [path.dirname(cuaDriver), env[pathKey]].filter(Boolean).join(path.delimiter)
  }

  return applyWindowsMsysBashEnvDefaults(env, isWindows)
}

export interface UserDeviceIpcDeps {
  hermesHome: string
  findOnPath: (command: string) => null | string
  /** A bundled (Store/MSIX) payload's tools dir, whose Git is a Git Bash candidate. */
  bundledToolsDir?: null | string
  rememberLog: (line: string) => void
  /** Test seam: host facts (default: this machine's). */
  host?: () => DescriptorHost
}

export interface UserDeviceIpcApi {
  dispose: () => void
}

export function registerUserDeviceIpc(deps: UserDeviceIpcDeps): UserDeviceIpcApi {
  const { rememberLog } = deps
  const settingsFile = path.join(app.getPath('userData'), USER_DEVICE_SETTINGS_FILE)
  const settings = readUserDeviceSettings(settingsFile)
  let facts: DeviceFacts | null = null
  const isWindows = process.platform === 'win32'

  const host =
    deps.host ??
    (() =>
      realDescriptorHost({
        appVersion: app.getVersion(),
        bundledToolsDir: deps.bundledToolsDir,
        findOnPath: deps.findOnPath,
        hermesToolsDirs: hermesToolsDirs(deps.hermesHome, process.env, isWindows)
      }))

  // Detection spawns sw_vers and walks tool dirs: once, on first use.
  const currentFacts = () => (facts ??= detectDeviceFacts(host(), settings.deviceId))

  const authority = new UserDeviceAuthority({
    deviceId: settings.deviceId,
    execHost: () => ({
      env: deviceExecEnv(process.env, isWindows, currentFacts().cuaDriver),
      isWindows,
      spawnCwd: currentFacts().descriptor.home
    }),
    agents: settings.agents,
    run: runDeviceExec,
    shell: () => currentFacts().shellExecutable
  })

  const state = (): UserDeviceState => ({ agents: authority.agents, descriptor: currentFacts().descriptor })

  ipcMain.handle('hermes:user-device:state', () => state())

  ipcMain.handle('hermes:user-device:set-mode', (_event, rawAgent: unknown, mode: unknown) => {
    const target = agent(rawAgent)

    if (!isUserDeviceMode(mode) || !target) {
      return state()
    }

    if (mode !== authority.modeFor(target)) {
      const agents = withAgentUserDeviceMode(authority.agents, target, mode)

      // Saved first: a failed save rejects with the mode unchanged here too, as the renderer shows it.
      writeUserDeviceSettings(settingsFile, { ...settings, agents })
      settings.agents = agents
      authority.setMode(target, mode)
      rememberLog(`[user-device] execution on this computer for one agent: ${mode}`)

      for (const win of BrowserWindow.getAllWindows()) {
        win.webContents.send(USER_DEVICE_CHANGED_CHANNEL, state())
      }
    }

    return state()
  })

  // A request with no agent is judged as the default agent of this machine, never as "any agent".
  ipcMain.handle('hermes:user-device:authorize', (_event, params, rawAgent: unknown) =>
    authority.authorize(params, agent(rawAgent) ?? {})
  )
  ipcMain.handle('hermes:user-device:grant', (_event, rawAgent: unknown, sessionId: unknown, scope: unknown) =>
    authority.grant(agent(rawAgent) ?? {}, String(sessionId || ''), scope === 'session' ? 'session' : 'once')
  )
  ipcMain.handle('hermes:user-device:exec', (_event, params, rawAgent: unknown) =>
    authority.exec(params, agent(rawAgent) ?? {})
  )
  ipcMain.handle('hermes:user-device:cancel', (_event, params) => authority.cancel(params))
  ipcMain.handle('hermes:user-device:release', (_event, params) => authority.release(params))

  return { dispose: () => authority.cancelAll() }
}

/** The `{connectionId, profile}` an IPC call names, or null when it is not one. */
function agent(raw: unknown): null | UserDeviceAgent {
  if (!raw || typeof raw !== 'object') {
    return null
  }

  const { connectionId, profile } = raw as Record<string, unknown>
  const text = (value: unknown) => (typeof value === 'string' ? value : null)

  return { connectionId: text(connectionId), profile: text(profile) }
}

/** Where PM installs tools for this user: `<hermes home>/tools`, plus `%LOCALAPPDATA%\hermes\tools` on Windows. */
export function hermesToolsDirs(hermesHome: string, env: NodeJS.ProcessEnv, isWindows: boolean): string[] {
  const dirs = [path.join(hermesHome, 'tools')]

  if (isWindows && env.LOCALAPPDATA) {
    dirs.push(path.join(env.LOCALAPPDATA, 'hermes', 'tools'))
  }

  return dirs.filter((dir, index) => dirs.indexOf(dir) === index && fs.existsSync(dir))
}
